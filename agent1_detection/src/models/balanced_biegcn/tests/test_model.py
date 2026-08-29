"""Smoke test: unified BalancedBiEGCN module runs end-to-end."""
import torch

from agent1_detection.src.models.balanced_biegcn.model import BalancedBiEGCN


def build_temporal_sequence(tx_data, n_timesteps=3):
    """Build per-timestep lists for the smoke test."""
    time_steps = tx_data.time_step
    unique_times = sorted(time_steps.unique().tolist())[:n_timesteps]
    
    x_seq, edge_seq, adj_seq, normal_idx_seq, abnormal_idx_seq = [], [], [], [], []
    for t in unique_times:
        node_mask = time_steps == t
        node_idx = torch.where(node_mask)[0]
        n_t = len(node_idx)
        
        src, dst = tx_data.edge_index_bi
        in_t = node_mask[src] & node_mask[dst]
        edges_t = tx_data.edge_index_bi[:, in_t]
        idx_remap = torch.full((tx_data.x.shape[0],), -1, dtype=torch.long)
        idx_remap[node_idx] = torch.arange(n_t)
        edges_t_remapped = idx_remap[edges_t]
        
        adj = torch.zeros((n_t, n_t), dtype=torch.float32)
        adj[edges_t_remapped[0], edges_t_remapped[1]] = 1.0
        
        labels_t = tx_data.y[node_mask]
        train_mask_t = tx_data.train_mask[node_mask]
        normal_idx = torch.where((labels_t == 1) & train_mask_t)[0]
        abnormal_idx = torch.where((labels_t == 0) & train_mask_t)[0]
        
        x_seq.append(tx_data.x[node_mask])
        edge_seq.append(edges_t_remapped)
        adj_seq.append(adj)
        normal_idx_seq.append(normal_idx)
        abnormal_idx_seq.append(abnormal_idx)
    
    return x_seq, edge_seq, adj_seq, normal_idx_seq, abnormal_idx_seq, unique_times


def main():
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    print(f"Loaded tx_data: x={tx_data.x.shape}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = BalancedBiEGCN(in_channels=182).to(device)
    model.eval()
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    x_seq, edge_seq, adj_seq, normal_seq, abnormal_seq, times = \
        build_temporal_sequence(tx_data, n_timesteps=3)
    
    # Move to device
    x_seq = [x.to(device) for x in x_seq]
    edge_seq = [e.to(device) for e in edge_seq]
    adj_seq = [a.to(device) for a in adj_seq]
    normal_seq = [n.to(device) for n in normal_seq]
    abnormal_seq = [a.to(device) for a in abnormal_seq]
    
    with torch.no_grad():
        embeddings, outputs = model(x_seq, edge_seq, adj_seq, normal_seq, abnormal_seq)
    
    print(f"\nUnified forward pass succeeded:")
    for t, emb, out in zip(times, embeddings, outputs):
        print(f"  t={t}: embedding shape {tuple(emb.shape)}, logits shape {tuple(out['logits'].shape)}")
    
    print("\nBalancedBiEGCN smoke test passed.")


if __name__ == "__main__":
    main()