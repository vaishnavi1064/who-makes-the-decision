"""Quick smoke test: does EvolveGCN-O run without errors on tx_data?"""
import torch
from agent1_detection.src.models.balanced_biegcn.evolve_gcn_o import EvolveGCNO


def main():
    # Load data
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    print(f"Loaded tx_data: x={tx_data.x.shape}, edges={tx_data.edge_index_bi.shape}")
    
    # Build a small synthetic temporal sequence by splitting nodes by time step
    # (real Balanced-BiEGCN training will iterate over real time steps)
    time_steps = tx_data.time_step
    unique_times = sorted(time_steps.unique().tolist())[:3]  # just first 3 timesteps for the smoke test
    
    x_seq, edge_seq = [], []
    for t in unique_times:
        node_mask = time_steps == t
        node_idx = torch.where(node_mask)[0]
        
        # Subset edges to edges where both endpoints are in this time step
        src, dst = tx_data.edge_index_bi
        in_t = node_mask[src] & node_mask[dst]
        edges_t = tx_data.edge_index_bi[:, in_t]
        
        # Remap node indices to 0..N_t-1
        idx_remap = torch.full((tx_data.x.shape[0],), -1, dtype=torch.long)
        idx_remap[node_idx] = torch.arange(len(node_idx))
        edges_t_remapped = idx_remap[edges_t]
        
        x_seq.append(tx_data.x[node_mask])
        edge_seq.append(edges_t_remapped)
        print(f"  t={t}: {node_mask.sum().item()} nodes, {edges_t.shape[1]} edges")
    
    # Run EvolveGCN-O
    model = EvolveGCNO(in_channels=182, out_channels=64)
    model.eval()
    with torch.no_grad():
        outs = model(x_seq, edge_seq)
    
    print(f"\nForward pass succeeded.")
    for i, out in enumerate(outs):
        print(f"  t={unique_times[i]}: output shape {out.shape}")


if __name__ == "__main__":
    main()