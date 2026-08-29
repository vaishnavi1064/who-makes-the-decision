"""Smoke test: does CSCT run on top of Bi-EvolveGCN output?"""
import torch
from agent1_detection.src.models.balanced_biegcn.bi_evolve_gcn import BiEvolveGCN
from agent1_detection.src.models.balanced_biegcn.csct import CSCT


def build_temporal_sequence(tx_data, n_timesteps=3):
    time_steps = tx_data.time_step
    unique_times = sorted(time_steps.unique().tolist())[:n_timesteps]
    
    x_seq, edge_seq, adj_seq, mask_seq, label_seq = [], [], [], [], []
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
        
        # Build dense adjacency for this timestep (small enough per timestep)
        adj = torch.zeros((n_t, n_t), dtype=torch.float32)
        adj[edges_t_remapped[0], edges_t_remapped[1]] = 1.0
        
        # Local labels and masks for this timestep
        labels_t = tx_data.y[node_mask]
        train_mask_t = tx_data.train_mask[node_mask]
        
        x_seq.append(tx_data.x[node_mask])
        edge_seq.append(edges_t_remapped)
        adj_seq.append(adj)
        mask_seq.append(train_mask_t)
        label_seq.append(labels_t)
    
    return x_seq, edge_seq, adj_seq, mask_seq, label_seq, unique_times


def main():
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    print(f"Loaded tx_data: x={tx_data.x.shape}, edges_bi={tx_data.edge_index_bi.shape}")
    
    x_seq, edge_seq, adj_seq, mask_seq, label_seq, times = \
        build_temporal_sequence(tx_data, n_timesteps=3)
    
    print(f"\nBuilt temporal sequence:")
    for t, x_t, e_t, mask_t, lab_t in zip(times, x_seq, edge_seq, mask_seq, label_seq):
        n_illicit = ((lab_t == 0) & mask_t).sum().item()
        n_licit = ((lab_t == 1) & mask_t).sum().item()
        print(f"  t={t}: {x_t.shape[0]} nodes, {e_t.shape[1]} edges, "
              f"train illicit={n_illicit}, train licit={n_licit}")
    
    # Step 1: Run Bi-EvolveGCN to get embeddings
    encoder = BiEvolveGCN(in_channels=182, proj_dim=32,
                          hidden_channels=64, out_channels=32)
    encoder.eval()
    
    with torch.no_grad():
        embeddings = encoder(x_seq, edge_seq)
    
    print(f"\nBi-EvolveGCN output dim: {encoder.out_channels}")
    
    # Step 2: Run CSCT on each timestep's embedding
    csct = CSCT(in_channels=encoder.out_channels, hidden_dim=128,
                epsilon=0.2, noise_mu=0.015, noise_sigma=0.005)
    csct.eval()
    
    print(f"CSCT built. Parameters: {sum(p.numel() for p in csct.parameters()):,}")
    
    print("\nRunning CSCT per timestep:")
    with torch.no_grad():
        for t, emb_t, adj_t, mask_t, lab_t in zip(times, embeddings, adj_seq,
                                                  mask_seq, label_seq):
            # Get indices of train-labeled illicit/licit nodes within this timestep
            illicit_idx = torch.where((lab_t == 0) & mask_t)[0]
            licit_idx = torch.where((lab_t == 1) & mask_t)[0]
            
            if len(licit_idx) == 0:
                print(f"  t={t}: skipping (no train-labeled licit nodes)")
                continue
            
            out = csct(emb_t, adj_t, normal_indices=licit_idx,
                       abnormal_indices=illicit_idx)
            
            print(f"  t={t}:")
            print(f"    logits shape:     {out['logits'].shape}")
            print(f"    X_c shape:        {out['X_c'].shape}")
            print(f"    Selected I_a:     {len(out['I_a'])} normal nodes "
                  f"(epsilon=0.2 of {len(licit_idx)})")
            print(f"    X_n shape:        {out['X_n'].shape}")
            print(f"    X_aa shape:       {out['X_aa'].shape}")
    
    print("\nCSCT smoke test passed.")


if __name__ == "__main__":
    main()