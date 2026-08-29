"""
Training/config presets for WalletGAT.

`SANITY` is sized to run to completion on a small/shared 8GB GPU (this
machine) as a fast correctness check — small batch, low fanout, one seed.
`FULL` is the real multi-seed run, sized for a machine with more dedicated
GPU memory.

Both use mini-batch (neighbor-sampled) training — see train.py's docstring
for why full-batch OOMs on this graph. "Full" doesn't mean full-batch, it
means a larger batch_size/fanout and all 5 seeds; raise batch_size/
num_neighbors further if the handoff machine has more VRAM to spare.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class WalletGNNConfig:
    # Architecture (WalletGAT)
    hidden_channels: int = 64
    heads: int = 4
    dropout: float = 0.3

    # Optimization
    lr: float = 0.005
    weight_decay: float = 5e-4
    max_epochs: int = 200
    patience: int = 15

    # Mini-batch sampling
    batch_size: int = 1024
    num_neighbors: list[int] = field(default_factory=lambda: [15, 10])

    # Matches Agent 1's (Balanced-BiEGCN) seed convention for consistency.
    seeds: list[int] = field(default_factory=lambda: [1, 7, 42, 123, 999])


# Quick correctness check on this machine: 1 seed, small batch/fanout, capped
# epochs. Confirms model + data + training loop are wired correctly without
# committing to a multi-hour run or risking OOM on an 8GB shared GPU.
SANITY = WalletGNNConfig(
    max_epochs=20,
    patience=5,
    batch_size=512,
    num_neighbors=[10, 5],
    seeds=[42],
)

# The real run, for a machine with more/dedicated GPU memory: all 5 seeds,
# full patience/epoch budget, larger batch + fanout per step.
FULL = WalletGNNConfig(
    max_epochs=200,
    patience=15,
    batch_size=4096,
    num_neighbors=[25, 15],
    seeds=[1, 7, 42, 123, 999],
)

PRESETS = {"sanity": SANITY, "full": FULL}
