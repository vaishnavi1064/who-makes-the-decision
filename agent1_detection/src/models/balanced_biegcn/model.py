"""
Balanced-BiEGCN: unified model wrapping the encoder and classifier.

The model has two parts:
  1. Bi-EvolveGCN encoder produces temporal node embeddings.
  2. CSCT classifier takes those embeddings, generates pseudo-anomalies,
     and outputs classification logits.

The forward() method runs both parts and returns the CSCT output dict
(plus the encoder embeddings, which the loss functions need separately).

Reference: Xiao & Yin, "Balanced-BiEGCN", Entropy 27(10), 1045, 2025.
"""
import torch
import torch.nn as nn

from agent1_detection.src.models.balanced_biegcn.bi_evolve_gcn import BiEvolveGCN
from agent1_detection.src.models.balanced_biegcn.csct import CSCT


class BalancedBiEGCN(nn.Module):
    """
    Unified Balanced-BiEGCN model.
    
    Args:
        in_channels:     Input feature dim (182 for Elliptic++ tx_data).
        proj_dim:        Input projection dim in EvolveGCN-O (32).
        hidden_channels: Hidden dim between EvolveGCN-O layers (64).
        out_channels:    Output dim per direction in Bi-EvolveGCN (32).
                         Final embedding dim is 2 * out_channels = 64.
        csct_hidden:     Hidden dim in CSCT's 3-layer MLP (128).
        epsilon:         Fraction of normal nodes converted to pseudo-anomalies (0.2).
        noise_mu:        Mean of Gaussian noise in CSCT (0.015).
        noise_sigma:     Std-dev of Gaussian noise in CSCT (0.005).
    """
    
    def __init__(self,
                 in_channels: int = 182,
                 proj_dim: int = 32,
                 hidden_channels: int = 64,
                 out_channels: int = 32,
                 csct_hidden: int = 128,
                 epsilon: float = 0.2,
                 noise_mu: float = 0.015,
                 noise_sigma: float = 0.005):
        super().__init__()
        
        self.encoder = BiEvolveGCN(
            in_channels=in_channels,
            proj_dim=proj_dim,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
        )
        
        self.classifier = CSCT(
            in_channels=self.encoder.out_channels,  # 2 * out_channels = 64
            hidden_dim=csct_hidden,
            epsilon=epsilon,
            noise_mu=noise_mu,
            noise_sigma=noise_sigma,
        )
    
    def encode(self, x_seq, edge_seq):
        """Run only the encoder. Returns list of per-timestep embeddings."""
        return self.encoder(x_seq, edge_seq)
    
    def classify(self, embedding, adj_matrix, normal_indices, abnormal_indices):
        """Run CSCT on a single timestep's embedding."""
        return self.classifier(embedding, adj_matrix, normal_indices, abnormal_indices)
    
    def forward(self, x_seq, edge_seq, adj_seq, normal_indices_seq, abnormal_indices_seq):
        """
        Full forward pass: encoder then CSCT per timestep.
        
        Args:
            x_seq:                 list of T tensors, each [N_t, in_channels]
            edge_seq:              list of T edge_index tensors
            adj_seq:               list of T dense adjacency matrices [N_t, N_t]
            normal_indices_seq:    list of T tensors of normal node indices per timestep
            abnormal_indices_seq:  list of T tensors of abnormal node indices per timestep
        
        Returns:
            embeddings: list of T tensors [N_t, encoder.out_channels]
            outputs:    list of T dicts from CSCT (logits, X_c, X_n, X_aa, I_a, I_b)
        """
        embeddings = self.encoder(x_seq, edge_seq)
        outputs = []
        for emb, adj, normal_idx, abnormal_idx in zip(
            embeddings, adj_seq, normal_indices_seq, abnormal_indices_seq
        ):
            out = self.classifier(emb, adj, normal_idx, abnormal_idx)
            outputs.append(out)
        return embeddings, outputs