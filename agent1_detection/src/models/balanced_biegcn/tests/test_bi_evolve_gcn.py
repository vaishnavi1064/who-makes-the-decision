"""Smoke test: does Bi-EvolveGCN run end-to-end on tx_data?"""
import torch
from agent1_detection.src.models.balanced_biegcn.bi_evolve_gcn import BiEvolveGCN


def build_temporal_sequence(tx_data, n_timesteps=3):
    """Slice tx_data into a list of per-timestep subgraphs."""
    time_steps = tx_data.time_step
    unique_times = sorted(time_steps.unique().tolist())[:n_timesteps]
    
    x_seq, edge_seq = [], []
    for t in unique_times:
        node_mask = time_steps == t
        node_idx = torch.where(node_mask)[0]
        
        src, dst = tx_data.edge_index_bi
        in_t = node_mask[src] & node_mask[dst]
        edges_t = tx_data.edge_index_bi[:, in_t]
        
        idx_remap = torch.full((tx_data.x.shape[0],), -1, dtype=torch.long)
        idx_remap[node_idx] = torch.arange(len(node_idx))
        edges_t_remapped = idx_remap[edges_t]
        
        x_seq.append(tx_data.x[node_mask])
        edge_seq.append(edges_t_remapped)
    
    return x_seq, edge_seq, unique_times


def main():
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    print(f"Loaded tx_data: x={tx_data.x.shape}, edges_bi={tx_data.edge_index_bi.shape}")
    
    x_seq, edge_seq, times = build_temporal_sequence(tx_data, n_timesteps=3)
    print(f"\nBuilt temporal sequence: {len(x_seq)} time steps")
    for t, x_t, e_t in zip(times, x_seq, edge_seq):
        print(f"  t={t}: {x_t.shape[0]} nodes, {e_t.shape[1]} edges")
    
    model = BiEvolveGCN(in_channels=182, proj_dim=32, hidden_channels=64, out_channels=32)
    model.eval()
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nBi-EvolveGCN built. Total parameters: {n_params:,}")
    print(f"Per-direction out dim: {model.out_channels_per_direction}")
    print(f"Concatenated out dim:  {model.out_channels}")
    
    with torch.no_grad():
        outs = model(x_seq, edge_seq)
    
    print(f"\nForward pass succeeded.")
    for t, out in zip(times, outs):
        print(f"  t={t}: output shape {out.shape}  "
              f"(should be [N_t, {model.out_channels}])")
    
    # Quick sanity check: forward and backward halves should differ
    out_t0 = outs[0]
    fwd_half = out_t0[:, :model.out_channels_per_direction]
    bwd_half = out_t0[:, model.out_channels_per_direction:]
    diff = (fwd_half - bwd_half).abs().mean().item()
    print(f"\nForward/backward embedding mean abs difference at t=1: {diff:.4f}")
    print("(If ~0.0 something is wrong. Should be > 0 since they're different paths.)")


if __name__ == "__main__":
    main()