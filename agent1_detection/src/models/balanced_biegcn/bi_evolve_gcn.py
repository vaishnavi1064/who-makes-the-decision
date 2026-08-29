"""
Bi-EvolveGCN: bidirectional temporal feature fusion.

Wraps two EvolveGCN-O encoders:
  - Forward pass:  processes time steps in order 1 -> 2 -> ... -> T
  - Backward pass: processes time steps in reverse T -> T-1 -> ... -> 1
Then concatenates the two output embeddings per node.

Component 1 of Balanced-BiEGCN (Xiao & Yin, Entropy 2025, Section 3.1).

Note: we use an input-projection variant of EvolveGCN-O. The first layer 
projects high-dim input features down to a working dim (proj_dim), so the 
LSTM that evolves the GCN weight matrix stays tractable in memory.
"""
import torch
import torch.nn as nn
from agent1_detection.src.models.balanced_biegcn.evolve_gcn_o import EvolveGCNO


class BiEvolveGCN(nn.Module):
    """
    Two-layer bidirectional EvolveGCN-O encoder.
    
    Forward direction:  layer1 (in -> hidden via projection) -> ReLU -> layer2 -> out_per_dir
    Backward direction: same architecture, processes time steps in reverse
    Output: concat(X_fwd, X_bwd) of dim 2 * out_per_dir.
    
    Args:
        in_channels:     Input node feature dim (e.g. 182 for tx_data).
        proj_dim:        Working dim after input projection. Keep small 
                         (<=64) so the evolving LSTM stays tractable.
        hidden_channels: Output of layer 1 (and input of layer 2).
        out_channels:    Output dim per direction.
    """
    
    def __init__(self, in_channels: int, proj_dim: int = 32,
                 hidden_channels: int = 64, out_channels: int = 32):
        super().__init__()
        
        # Forward direction. First layer projects high-dim input down.
        self.fwd_layer1 = EvolveGCNO(in_channels, hidden_channels,
                                     proj_channels=proj_dim)
        self.fwd_layer2 = EvolveGCNO(hidden_channels, out_channels)
        
        # Backward direction. Same architecture.
        self.bwd_layer1 = EvolveGCNO(in_channels, hidden_channels,
                                     proj_channels=proj_dim)
        self.bwd_layer2 = EvolveGCNO(hidden_channels, out_channels)
        
        self.relu = nn.ReLU()
        self.out_channels_per_direction = out_channels
        self.out_channels = 2 * out_channels  # after concat
    
    def _run_direction(self, layer1, layer2, x_seq, edge_seq):
        h1 = layer1(x_seq, edge_seq)
        h1 = [self.relu(h) for h in h1]
        h2 = layer2(h1, edge_seq)
        return h2
    
    def forward(self, x_seq, edge_seq):
        fwd_outs = self._run_direction(
            self.fwd_layer1, self.fwd_layer2, x_seq, edge_seq
        )
        
        x_seq_rev = list(reversed(x_seq))
        edge_seq_rev = list(reversed(edge_seq))
        bwd_outs_rev = self._run_direction(
            self.bwd_layer1, self.bwd_layer2, x_seq_rev, edge_seq_rev
        )
        bwd_outs = list(reversed(bwd_outs_rev))
        
        outs = []
        for fwd_t, bwd_t in zip(fwd_outs, bwd_outs):
            outs.append(torch.cat([fwd_t, bwd_t], dim=1))
        return outs