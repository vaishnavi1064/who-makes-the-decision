"""
Training script for Balanced-BiEGCN on Elliptic++ transaction data.

Training protocol:
  - Transductive: encoder sees full graph during training, loss is masked
    to train-period labels only
  - Per-epoch validation on time steps 35-41 (illicit-class F1, pos_label=0)
  - Early stopping with patience based on best validation F1
  - Best checkpoint saved by validation F1
  - Per-component loss logging (bce, ada, ssa, total) + val F1 per epoch

Hyperparameters follow Xiao & Yin (2025) where applicable:
  - Adam optimizer, lr=0.001
  - epsilon=0.2, sigma=0.005, mu=0.015, l=0.4 (Eq. 13)
  - 50 epochs max (paper used 100; reduced for first run)
"""
import os
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score

from agent1_detection.src.models.balanced_biegcn.model import BalancedBiEGCN
from agent1_detection.src.models.balanced_biegcn.losses import BalancedBiEGCNLoss


# =========================================================================
# Data preparation: slice tx_data into per-timestep subgraphs
# =========================================================================

def build_per_timestep_data(tx_data, device):
    """
    Slice tx_data into a list of per-timestep dicts, each containing
    everything the model and losses need for one time step.
    
    Done once at startup. The returned list is then iterated each epoch.
    
    Returns:
        list of dicts, one per timestep, with keys:
          't', 'x', 'edge_index', 'adj', 'labels', 'train_mask',
          'val_mask', 'test_mask', 'normal_idx', 'abnormal_idx'
    """
    time_steps = tx_data.time_step
    unique_times = sorted(time_steps.unique().tolist())
    
    print(f"Building per-timestep subgraphs for {len(unique_times)} timesteps...")
    
    timestep_data = []
    for t in unique_times:
        node_mask = time_steps == t
        node_idx = torch.where(node_mask)[0]
        n_t = len(node_idx)
        
        # Subset edges to this timestep
        src, dst = tx_data.edge_index_bi
        in_t = node_mask[src] & node_mask[dst]
        edges_t = tx_data.edge_index_bi[:, in_t]
        
        # Remap node indices to 0..n_t-1
        idx_remap = torch.full((tx_data.x.shape[0],), -1, dtype=torch.long)
        idx_remap[node_idx] = torch.arange(n_t)
        edges_t_remapped = idx_remap[edges_t]
        
        # Build dense adjacency for L_ada
        adj = torch.zeros((n_t, n_t), dtype=torch.float32)
        adj[edges_t_remapped[0], edges_t_remapped[1]] = 1.0
        
        # Per-timestep labels and masks
        labels_t = tx_data.y[node_mask]
        train_mask_t = tx_data.train_mask[node_mask]
        val_mask_t = tx_data.val_mask[node_mask]
        test_mask_t = tx_data.test_mask[node_mask]
        
        # Indices for CSCT (only train-labeled nodes)
        normal_idx = torch.where((labels_t == 1) & train_mask_t)[0]
        abnormal_idx = torch.where((labels_t == 0) & train_mask_t)[0]
        
        timestep_data.append({
            "t": t,
            "x": tx_data.x[node_mask].to(device),
            "edge_index": edges_t_remapped.to(device),
            "adj": adj.to(device),
            "labels": labels_t.to(device),
            "train_mask": train_mask_t.to(device),
            "val_mask": val_mask_t.to(device),
            "test_mask": test_mask_t.to(device),
            "normal_idx": normal_idx.to(device),
            "abnormal_idx": abnormal_idx.to(device),
        })
    
    return timestep_data


# =========================================================================
# Training and validation
# =========================================================================

def train_one_epoch(model, loss_fn, optimizer, timestep_data):
    """
    One training epoch: forward+backward through every train-period timestep,
    one optimizer step per timestep.
    
    Returns:
        dict with mean loss values across the epoch's train timesteps.
    """
    model.train()
    losses_accumulated = {"bce": 0.0, "ada": 0.0, "ssa": 0.0, "total": 0.0}
    n_train_steps = 0
    
    for step_data in timestep_data:
        # Only train on timesteps with both classes in the train mask
        if len(step_data["normal_idx"]) == 0 or len(step_data["abnormal_idx"]) == 0:
            continue
        # Skip non-train timesteps for training
        if not step_data["train_mask"].any():
            continue
        
        optimizer.zero_grad()
        
        # We forward through a single timestep here.
        # Encoder is fed a 1-element list, returns 1-element list.
        embeddings = model.encoder([step_data["x"]], [step_data["edge_index"]])
        emb = embeddings[0]
        
        csct_output = model.classifier(
            emb,
            step_data["adj"],
            normal_indices=step_data["normal_idx"],
            abnormal_indices=step_data["abnormal_idx"],
        )
        
        loss_dict = loss_fn(
            csct_output=csct_output,
            adj_matrix=step_data["adj"],
            X_input=emb,
            labels=step_data["labels"],
            train_mask=step_data["train_mask"],
        )
        
        loss_dict["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        losses_accumulated["bce"] += loss_dict["bce"].item()
        losses_accumulated["ada"] += loss_dict["ada"].item()
        losses_accumulated["ssa"] += loss_dict["ssa"].item()
        losses_accumulated["total"] += loss_dict["total"].item()
        n_train_steps += 1
    
    if n_train_steps == 0:
        return {"bce": 0.0, "ada": 0.0, "ssa": 0.0, "total": 0.0}
    
    return {k: v / n_train_steps for k, v in losses_accumulated.items()}


@torch.no_grad()
def evaluate(model, timestep_data, mask_key="val_mask"):
    """
    Run model on every timestep, collect predictions on labeled nodes
    in the chosen mask (val_mask or test_mask), compute illicit-class F1.
    
    pos_label=0 because in our convention 0=illicit, 1=licit.
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    
    for step_data in timestep_data:
        if not step_data[mask_key].any():
            continue
        
        embeddings = model.encoder([step_data["x"]], [step_data["edge_index"]])
        emb = embeddings[0]
        
        # For evaluation we don't need pseudo-anomaly generation, but the CSCT
        # classifier expects normal/abnormal indices. We pass empty tensors;
        # the MLP still runs on X (no replacement). To make this safe, we use
        # a dummy normal_idx with a single placeholder.
        n = emb.shape[0]
        dummy_normal = torch.arange(min(2, n), device=emb.device)
        dummy_abnormal = torch.arange(min(1, n), device=emb.device)
        
        csct_output = model.classifier(
            emb, step_data["adj"],
            normal_indices=dummy_normal,
            abnormal_indices=dummy_abnormal,
        )
        
        logits = csct_output["logits"]
        preds = logits.argmax(dim=1)
        
        mask = step_data[mask_key]
        all_preds.append(preds[mask].cpu())
        all_labels.append(step_data["labels"][mask].cpu())
    
    if not all_preds:
        return 0.0, 0.0, 0.0
    
    preds_np = torch.cat(all_preds).numpy()
    labels_np = torch.cat(all_labels).numpy()
    
    f1 = f1_score(labels_np, preds_np, pos_label=0, zero_division=0)
    prec = precision_score(labels_np, preds_np, pos_label=0, zero_division=0)
    rec = recall_score(labels_np, preds_np, pos_label=0, zero_division=0)
    
    return f1, prec, rec


# =========================================================================
# Main training loop
# =========================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_path", type=str, default="outputs/tx_data.pt")
    parser.add_argument("--checkpoint_dir", type=str,
                        default="outputs/checkpoints/balanced_biegcn")
    args = parser.parse_args()
    
    # Reproducibility
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")
    print(f"Seed:   {args.seed}")
    print(f"Max epochs: {args.max_epochs}, patience: {args.patience}")
    print()
    
    # Data
    print("Loading data...")
    tx_data = torch.load(args.data_path, weights_only=False)
    timestep_data = build_per_timestep_data(tx_data, device)
    print(f"Loaded {len(timestep_data)} timesteps")
    print(f"Class weights: {tx_data.class_weights.tolist()}")
    print()
    
    # Model
    model = BalancedBiEGCN(in_channels=182).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    # Loss + optimizer
    loss_fn = BalancedBiEGCNLoss(
        l_weight=0.4,
        class_weights=tx_data.class_weights,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Checkpoint dir
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "best.pt"
    
    # Training loop with early stopping
    best_val_f1 = -1.0
    best_epoch = -1
    epochs_since_improvement = 0
    
    print("\n" + "=" * 80)
    print("TRAINING")
    print("=" * 80)
    print(f"{'Epoch':>6} {'bce':>8} {'ada':>8} {'ssa':>8} {'total':>8} "
          f"{'val_F1':>8} {'val_P':>8} {'val_R':>8} {'time(s)':>8}")
    print("-" * 80)
    
    start_time = time.time()
    
    for epoch in range(1, args.max_epochs + 1):
        ep_start = time.time()
        
        train_losses = train_one_epoch(model, loss_fn, optimizer, timestep_data)
        val_f1, val_prec, val_rec = evaluate(model, timestep_data, mask_key="val_mask")
        
        ep_time = time.time() - ep_start
        
        # Track best
        improved = val_f1 > best_val_f1
        if improved:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_since_improvement = 0
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_f1": val_f1,
                "val_prec": val_prec,
                "val_rec": val_rec,
            }, best_ckpt_path)
        else:
            epochs_since_improvement += 1
        
        marker = " *" if improved else ""
        print(f"{epoch:>6d} "
              f"{train_losses['bce']:>8.4f} {train_losses['ada']:>8.4f} "
              f"{train_losses['ssa']:>8.4f} {train_losses['total']:>8.4f} "
              f"{val_f1:>8.4f} {val_prec:>8.4f} {val_rec:>8.4f} "
              f"{ep_time:>8.1f}{marker}")
        
        if epochs_since_improvement >= args.patience:
            print(f"\nEarly stopping triggered (no val F1 improvement in "
                  f"{args.patience} epochs)")
            break
    
    total_time = time.time() - start_time
    print("-" * 80)
    print(f"\nTraining complete in {total_time/60:.1f} minutes")
    print(f"Best epoch: {best_epoch}, best val F1 (illicit): {best_val_f1:.4f}")
    print(f"Checkpoint saved to: {best_ckpt_path}")


if __name__ == "__main__":
    main()