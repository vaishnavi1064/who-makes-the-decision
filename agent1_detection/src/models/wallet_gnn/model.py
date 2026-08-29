"""
WalletGAT — 2-layer GATv2 classifier over the wallet (Actor) graph.

This is the model that does not exist anywhere else in this codebase: real
message-passing over AddrAddr edges, producing a per-wallet illicit_score.
(model3-gtct's "GAT + wallet" pools *static* wallet features into a
*transaction*-level classifier — it never runs a GNN layer over the wallet
graph itself. Confirmed by reading model3_gtct/wallet_lookup.py: it's a
mean-pool of raw features, no torch_geometric conv anywhere in that path.)

Architecture choice: GATv2, mirroring model3-gtct's own ablation finding
(GAT > GIN > GraphSAGE > GCN on this dataset's transaction graph) — the
wallet graph is a different graph, but there's no reason to assume a
different backbone would win here without evidence, so start from the
already-validated choice.
"""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


class WalletGAT(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64,
                 out_channels: int = 2, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATv2Conv(in_channels, hidden_channels, heads=heads,
                                concat=True, dropout=dropout)
        self.conv2 = GATv2Conv(hidden_channels * heads, hidden_channels,
                                heads=1, concat=False, dropout=dropout)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.elu(x)
        return self.classifier(x)  # raw logits, [N, 2]
