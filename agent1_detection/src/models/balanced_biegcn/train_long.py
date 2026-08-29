"""
Training script for Balanced-BiEGCN with extended training window.

This is identical to train.py except for the temporal split:
  - Train: timesteps 1-39 (absorbs val period into training)
  - Val (early stopping only): timesteps 40-41
  - Test: timesteps 42-49 (unchanged)

This matches the protocol used in the GTCT "Step 4: Train+val retrain"
experiment, allowing apples-to-apples comparison between our two models.

NOTE: This protocol uses what was originally validation data for training.
The motivation is data recency — training on timesteps closer to the test
period (42-49) generally improves generalization in non-stationary fraud
data. Trade-off: smaller held-out validation (only 2 timesteps) means
noisier early-stopping signal.

All other hyperparameters are identical to train.py:
  - Adam, lr=0.001
  - Class weights from pipeline
  - ε=0.2, σ=0.005, μ=0.015, ℓ=0.4
  - patience=15
"""
import os
import time
import argparse
from pathlib import Path

import torch
from sklearn.metrics import f1_score, precision_score, recall_score

from agent1_detection.src.models.balanced_biegcn.model import BalancedBiEGCN
from agent1_detection.src.models.balanced_biegcn.losses import BalancedBiEGCNLoss


# Extended split for this protocol
TRAIN_TIMESTEPS_LONG = set(range(1, 40))   # 1..39 inclusive
VAL_TIMESTEPS_LONG   = set(range(40, 42))  # 40, 41
TEST_TIMESTEPS_LONG  = set(range(42, 50))  # 42..49 inclusive (unchanged)


# =========================================================================
# Data preparation: slice tx_data into per-timestep subgraphs
# Builds masks from scratch based on TRAIN_TIMESTEPS_LONG etc.
# =========================================================================

def build_per_timestep_data_long(tx_data, device):
    """
    Build per-timestep subgraphs using the EXTENDED split:
      train = 1-39, val = 40-41, test = 42-49.
    
    Overrides the train_mask / val_mask from tx_data with the new split.
    Test mask is unchanged.
    """
    time_steps = tx_data.time_step
    unique_times = sorted(time_steps.unique().tolist())
    
    print(f"Building per-timestep subgraphs with EXTENDED split:")
    print(f"  Train: timesteps {min(TRAIN_TIMESTEPS_LONG)}-{max(TRAIN_TIMESTEPS_LONG)}")
    print(f"  Val:   timesteps {min(VAL_TIMESTEPS_LONG)}-{max(VAL_TIMESTEPS_LONG)}")
    print(f"  Test:  timesteps {min(TEST_TIMESTEPS_LONG)}-{max(TEST_TIMESTEPS_LONG)}")
    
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
        
        # Per-timestep labels
        labels_t = tx_data.y[node_mask]
        labeled_t = labels_t != -1
        
        # Build masks using the extended split
        # Note: train/val/test only apply to labeled nodes
        if t in TRAIN_TIMESTEPS_LONG:
            train_mask_t = labeled_t.clone()
            val_mask_t = torch.zeros_like(labeled_t)
            test_mask_t = torch.zeros_like(labeled_t)
        elif t in VAL_TIMESTEPS_LONG:
            train_mask_t = torch.zeros_like(labeled_t)
            val_mask_t = labeled_t.clone()
            test_mask_t = torch.zeros_like(labeled_t)
        elif t in TEST_TIMESTEPS_LONG:
            train_mask_t = torch.zeros_like(labeled_t)
            val_mask_t = torch.zeros_like(labeled_t)
            test_mask_t = labeled_t.clone()
        else:
            # Shouldn't happen given the dataset has timesteps 1-49
            train_mask_t = torch.zeros_like(labeled_t)
            val_mask_t = torch.zeros_like(labeled_t)
            test_mask_t = torch.zeros_like(labeled_t)
        
        # Indices for CSCT (only train-labeled nodes; same convention as train.py)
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
# Identical to train.py — these are independent of the split definition.
# =========================================================================

def train_one_epoch(model, loss_fn, optimizer, timestep_data):
    model.train()
    losses_accumulated = {"bce": 0.0, "ada": 0.0, "ssa": 0.0, "total": 0.0}
    n_train_steps = 0
    
    for step_data in timestep_data:
        if len(step_data["normal_idx"]) == 0 or len(step_data["abnormal_idx"]) == 0:
            continue
        if not step_data["train_mask"].any():
            continue
        
        optimizer.zero_grad()
        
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
    model.eval()
    all_preds, all_labels = [], []
    
    for step_data in timestep_data:
        if not step_data[mask_key].any():
            continue
        
        embeddings = model.encoder([step_data["x"]], [step_data["edge_index"]])
        emb = embeddings[0]
        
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
    
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")
    print(f"Seed:   {args.seed}")
    print(f"Max epochs: {args.max_epochs}, patience: {args.patience}")
    print(f"PROTOCOL: extended (train 1-39, val 40-41, test 42-49)\n")
    
    print("Loading data...")
    tx_data = torch.load(args.data_path, weights_only=False)
    timestep_data = build_per_timestep_data_long(tx_data, device)
    print(f"Loaded {len(timestep_data)} timesteps")
    print(f"Class weights: {tx_data.class_weights.tolist()}\n")
    
    model = BalancedBiEGCN(in_channels=182).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    loss_fn = BalancedBiEGCNLoss(
        l_weight=0.4,
        class_weights=tx_data.class_weights,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Use "_long" suffix so checkpoints don't collide with the 1-34 split work
    best_ckpt_path = ckpt_dir / f"best_seed{args.seed}_long.pt"
    
    best_val_f1 = -1.0
    best_epoch = -1
    epochs_since_improvement = 0
    
    print("\n" + "=" * 80)
    print("TRAINING (extended split)")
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
                "protocol": "long_1_39",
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