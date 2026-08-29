"""
CSCT: Classifier based on Sample Class Transformation.

Component 2 of Balanced-BiEGCN (Xiao & Yin, Entropy 2025, Section 3.2).

Idea: Address class imbalance by generating "pseudo-anomalous" samples 
during training. We take a fraction epsilon of normal nodes, transform them 
into hard-to-distinguish abnormal samples via:
  1. Neighbor embedding: X_a' = A[I_a, :] @ X_a    (Eq. 4)
  2. Noise injection:    X_n  = X[I_a] + Gaussian(mu, sigma^2)  (Eq. 5)
  3. FC + ReLU on X_a' produces transformed features
  4. Replace original normal nodes in the feature matrix with these   (Eq. 6)
  5. Run 3-layer MLP for classification                                (Eq. 7)

Returns:
  - P: classification logits/probabilities
  - X_c: the modified feature matrix after replacement
  - X_n: the noisy samples (used by L_ssa loss in Phase 4)
  - X_aa: the FC-transformed samples (used as the new "abnormal" class)
  - I_a: indices of selected normal nodes (used by both custom losses)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CSCT(nn.Module):
    """
    CSCT classifier.
    
    Args:
        in_channels:  Input feature dim (= Bi-EvolveGCN output dim, e.g. 64).
        hidden_dim:   Hidden size for the 3-layer MLP head.
        epsilon:      Fraction of normal nodes to convert to pseudo-anomalies.
                      Paper found 0.2 optimal.
        noise_mu:     Mean of Gaussian noise added to selected nodes.
                      Paper found 0.015 optimal.
        noise_sigma:  Std-dev of Gaussian noise. Paper found 0.005 optimal.
    """
    
    def __init__(self, in_channels: int, hidden_dim: int = 128,
                 epsilon: float = 0.2, noise_mu: float = 0.015,
                 noise_sigma: float = 0.005):
        super().__init__()
        self.in_channels = in_channels
        self.epsilon = epsilon
        self.noise_mu = noise_mu
        self.noise_sigma = noise_sigma
        
        # FC + ReLU after the adjacency-embedded features (Eq. 6)
        self.fc_transform = nn.Linear(in_channels, in_channels)
        
        # 3-layer MLP for classification (Eq. 7): FC -> ReLU -> FC -> ReLU -> FC
        self.classifier = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),  # 2 classes: illicit (0), licit (1)
        )
    
    def forward(self, X, adj_matrix, normal_indices, abnormal_indices):
        """
        Forward pass with CSCT pseudo-anomaly generation.
        
        Args:
            X:                [N, in_channels] node embeddings from Bi-EvolveGCN
            adj_matrix:       [N, N] dense adjacency for this timestep
            normal_indices:   indices of confirmed licit nodes in this batch
            abnormal_indices: indices of confirmed illicit nodes (used by 
                              losses, not the forward pass directly)
        
        Returns:
            dict with:
              logits:    [N, 2] classification logits
              X_c:       [N, in_channels] feature matrix after replacement
              X_n:       [n_selected, in_channels] noisy samples (for L_ssa)
              X_aa:      [n_selected, in_channels] FC-transformed samples
              I_a:       indices of replaced normal nodes
              I_b:       abnormal_indices (passed through for loss computation)
        """
        N = X.shape[0]
        device = X.device
        
        # --- Step 1: Select fraction epsilon of normal nodes ---
        n_select = max(1, int(self.epsilon * len(normal_indices)))
        perm = torch.randperm(len(normal_indices), device=device)[:n_select]
        I_a = normal_indices[perm]  # indices of nodes we'll transform
        
        X_a = X[I_a]  # original features of selected normal nodes
        
        # --- Step 2: Neighbor embedding (Eq. 4) ---
        # X_a' = A[I_a, :] @ X
        # adj_matrix[I_a, :] picks rows for selected nodes; @ X aggregates 
        # over neighbors. This gives each selected node a representation 
        # built from its neighbors' features.
        X_a_neighbor = adj_matrix[I_a] @ X
        
        # --- Step 3: Noise injection (Eq. 5) ---
        # X_n = X[I_a] + Gaussian(mu, sigma^2)
        # These are the "noisy" original features (used by L_ssa loss).
        noise = torch.randn_like(X_a) * self.noise_sigma + self.noise_mu
        X_n = X_a + noise
        
        # --- Step 4: FC + ReLU transformation, then replace ---
        # The FC-transformed neighbor embeddings become the new "abnormal" 
        # feature vectors that get inserted back into the matrix.
        X_aa = F.relu(self.fc_transform(X_a_neighbor))
        
        # Replace selected normal nodes' features with X_aa
        X_c = X.clone()
        X_c[I_a] = X_aa
        
        # --- Step 5: Classification via 3-layer MLP ---
        logits = self.classifier(X_c)
        
        return {
            "logits": logits,
            "X_c": X_c,
            "X_n": X_n,
            "X_aa": X_aa,
            "I_a": I_a,
            "I_b": abnormal_indices,
        }