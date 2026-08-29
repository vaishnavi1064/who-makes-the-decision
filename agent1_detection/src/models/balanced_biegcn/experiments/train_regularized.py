"""
Training with regularization to reduce overfitting.

Changes vs train.py:
  - Weight decay 1e-4 on Adam (L2 regularization on all parameters)
  - Dropout 0.3 added to CSCT classifier MLP
  - Original 1-34 train, 35-41 val, 42-49 test split

Same architecture, same losses, same hyperparameters otherwise.
Goal: reduce train-val gap while preserving (or improving) test F1.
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
from agent1_detection.src.models.balanced_biegcn.train import (
    build_per_timestep_data, train_one_epoch, evaluate
)


def apply_dropout_to_csct(model, p=0.3):
    """
    Inject dropout layers into the CSCT classifier's MLP.
    The MLP is named `classifier` (a Sequential) inside the CSCT module.
    """
    csct = model.classifier  # this is the CSCT module
    if hasattr(csct, 'classifier') and isinstance(csct.classifier, nn.Sequential):
        new_layers = []
        for layer in csct.classifier:
            new_layers.append(layer)
            if isinstance(layer, nn.ReLU):
                new_layers.append(nn.Dropout(p))
        csct.classifier = nn.Sequential(*new_layers).to(next(model.parameters()).device)
        print(f"  Added dropout (p={p}) after each ReLU in CSCT MLP")
    else:
        print("  WARNING: could not locate CSCT MLP for dropout injection")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Seed:   {args.seed}")
    print(f"REGULARIZATION: weight_decay={args.weight_decay}, dropout={args.dropout}")
    print(f"Max epochs: {args.max_epochs}, patience: {args.patience}\n")
    
    print("Loading data...")
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    timestep_data = build_per_timestep_data(tx_data, device)
    print(f"Class weights: {tx_data.class_weights.tolist()}\n")
    
    model = BalancedBiEGCN(in_channels=182).to(device)
    apply_dropout_to_csct(model, p=args.dropout)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    loss_fn = BalancedBiEGCNLoss(
        l_weight=0.4,
        class_weights=tx_data.class_weights,
    ).to(device)
    
    # Adam with weight decay (= AdamW behavior on the weight decay component)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    
    ckpt_dir = Path("outputs/checkpoints/balanced_biegcn")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / f"best_seed{args.seed}_reg.pt"
    
    best_val_f1 = -1.0
    best_epoch = -1
    epochs_since_improvement = 0
    
    print("\n" + "=" * 80)
    print("TRAINING (regularized)")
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
                "regularization": {"weight_decay": args.weight_decay, "dropout": args.dropout},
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
            print(f"\nEarly stopping triggered")
            break
    
    total_time = time.time() - start_time
    print("-" * 80)
    print(f"\nTraining complete in {total_time/60:.1f} minutes")
    print(f"Best epoch: {best_epoch}, best val F1: {best_val_f1:.4f}")
    print(f"Checkpoint saved to: {best_ckpt_path}")


if __name__ == "__main__":
    main()