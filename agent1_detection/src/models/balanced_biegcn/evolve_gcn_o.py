"""
EvolveGCN-O implementation (LSTM variant) with input projection.

Based on: Pareja et al., "EvolveGCN: Evolving Graph Convolutional Networks 
for Dynamic Graphs", AAAI 2020.

EvolveGCN-O treats GCN weight matrices as the hidden state of an LSTM that 
evolves across time steps. At each time t:
    W_t = LSTM(W_{t-1})         (evolve weights)
    H_t = GCN(X_t, A_t; W_t)    (forward pass on time-t subgraph)

Note on dimensionality: the LSTM that evolves W has weight matrices of size 
~4*(in*out)^2, so the EvolveGCN-O layer cannot operate directly on high-dim 
features (e.g. 182-d Elliptic features with hidden 128 would need ~8 GB).
We add a learned input projection that maps high-dim features down to a 
working dim before EvolveGCN evolution. This is standard practice in
EvolveGCN implementations on real datasets.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class EvolveGCNO(nn.Module):
    """
    One EvolveGCN-O layer with optional input projection.
    
    Args:
        in_channels:  Input feature dimension.
        out_channels: Output feature dimension.
        proj_channels: If set, project input down to this dim before 
                       running EvolveGCN. The LSTM then evolves a 
                       (proj_channels x out_channels) weight matrix 
                       instead of (in_channels x out_channels).
                       This keeps memory usage tractable on high-dim data.
                       Set to None to disable projection.
        improved:     GCN improved flag.
    """
    
    def __init__(self, in_channels: int, out_channels: int,
                 proj_channels: int = None, improved: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Optional input projection. The "effective" input to EvolveGCN
        # is proj_channels if set, otherwise in_channels.
        self.proj = None
        eff_in = in_channels
        if proj_channels is not None and proj_channels != in_channels:
            self.proj = nn.Linear(in_channels, proj_channels)
            eff_in = proj_channels
        self.eff_in = eff_in
        
        # GCN weight matrix W has shape (eff_in, out_channels). Acts as 
        # the LSTM hidden state. We flatten it to a vector for the LSTM.
        self.weight_size = eff_in * out_channels
        
        # LSTM evolves the flattened weight matrix across time.
        self.weight_lstm = nn.LSTMCell(self.weight_size, self.weight_size)
        
        # Initial GCN weight (LSTM's initial hidden state).
        self.W_init = nn.Parameter(torch.empty(eff_in, out_channels))
        self.c_init = nn.Parameter(torch.zeros(1, self.weight_size))
        nn.init.xavier_uniform_(self.W_init)
        
        # The GCN itself.
        self.gcn = GCNConv(eff_in, out_channels, bias=False, improved=improved)
    
    def _reset_lstm_state(self, device):
        h = self.W_init.flatten().unsqueeze(0).to(device)
        c = self.c_init.to(device)
        return h, c
    
    def forward_step(self, x, edge_index, h, c):
        """One time step: evolve W via LSTM, then GCN forward pass."""
        # Apply input projection if configured
        if self.proj is not None:
            x = self.proj(x)
        
        # Evolve weight matrix
        h_new, c_new = self.weight_lstm(h, (h, c))
        
        # Reshape flat hidden state into the GCN weight matrix
        W = h_new.view(self.eff_in, self.out_channels)
        
        # Inject the evolved weight into the GCN and forward pass
        self.gcn.lin.weight = nn.Parameter(W.t(), requires_grad=False)
        out = self.gcn(x, edge_index)
        
        return out, h_new, c_new
    
    def forward(self, x_seq, edge_index_seq):
        """
        Forward over a full temporal sequence.
        
        Args:
            x_seq:          list of T tensors, each [N_t, in_channels]
            edge_index_seq: list of T tensors, each [2, E_t]
        Returns:
            outs: list of T tensors, each [N_t, out_channels]
        """
        h, c = self._reset_lstm_state(x_seq[0].device)
        outs = []
        for x_t, edge_index_t in zip(x_seq, edge_index_seq):
            out_t, h, c = self.forward_step(x_t, edge_index_t, h, c)
            outs.append(out_t)
        return outs