"""
Balanced-BiEGCN loss functions (Option A: separate functions + combiner).

Three losses combine into the total objective (Eq. 13):
    L = L_bce + l * L_ada + (1 - l) * L_ssa
with hyperparameter l = 0.4 (optimal per paper Section 4.5).

L_bce: standard weighted binary cross-entropy on classification logits.
L_ada: adjacency-distance adaptive loss (Eqs. 8-10).
       Pulls pseudo-anomaly nodes to have neighbor connectivity similar
       to real anomaly nodes.
L_ssa: symmetric space adjustment loss (Eq. 11).
       Pulls noisy pseudo-anomaly features to be close to real anomaly
       features in Euclidean space.

References: Xiao & Yin, "Balanced-BiEGCN", Entropy 27(10), 1045, 2025.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_lbce(logits: torch.Tensor,
                 labels: torch.Tensor,
                 mask: torch.Tensor,
                 class_weights: torch.Tensor) -> torch.Tensor:
    """
    Class-weighted binary cross-entropy (Eq. 12).
    
    Only computes loss over masked nodes (i.e. train-labeled nodes).
    class_weights[0] applies to label 0 (illicit), class_weights[1] to label 1 (licit).
    
    Args:
        logits:        [N, 2] raw classification logits.
        labels:        [N]   integer labels in {-1, 0, 1}; -1 ignored via mask.
        mask:          [N]   boolean mask for nodes to include in loss.
        class_weights: [2]   weight per class.
    
    Returns:
        Scalar tensor: the loss value.
    """
    if mask.sum() == 0:
        return logits.new_zeros(())
    return F.cross_entropy(
        logits[mask],
        labels[mask],
        weight=class_weights.to(logits.device),
    )


def compute_lada(X_c: torch.Tensor,
                 adj_matrix: torch.Tensor,
                 I_a: torch.Tensor,
                 I_b: torch.Tensor,
                 eps: float = 1e-8) -> torch.Tensor:
    """
    Adjacency Distance Adaptive Loss (Eqs. 8-10).
    
    For each node i, compute the aggregation degree F_i:
        S_{i,j} = cosine_similarity(X_c[i], X_c[j])  for edges (i,j)   (Eq. 8)
        F_i    = sum_j(S_{i,j}) / sum_j(A_{i,j})                       (Eq. 9)
    
    Then the loss minimises the gap between the mean F over real anomalies (I_b)
    and the mean F over pseudo-anomalies (I_a):
        L_ada = max(0, | mean(F[I_a]) - mean(F[I_b]) |)                (Eq. 10)
    
    Args:
        X_c:        [N, d] feature matrix after pseudo-anomaly replacement.
        adj_matrix: [N, N] dense adjacency matrix.
        I_a:        indices of pseudo-anomalies (the replaced nodes).
        I_b:        indices of real anomalies in the same batch.
        eps:        numerical floor for normalisation.
    
    Returns:
        Scalar tensor: the loss value.
    """
    # If either group is empty, the loss is undefined; return zero so it does
    # not contribute to the total gradient.
    if I_a.numel() == 0 or I_b.numel() == 0:
        return X_c.new_zeros(())
    
    # Row-normalise features for cosine similarity (Eq. 8 denominator).
    X_norm = F.normalize(X_c, p=2, dim=1, eps=eps)
    
    # Pairwise similarity. We only care about S_{i,j} for connected nodes
    # (the adjacency matrix masks out non-edges).
    sim = X_norm @ X_norm.t()              # [N, N]
    sim_on_edges = sim * adj_matrix        # zero out non-edges
    
    # Aggregation degree per node (Eq. 9).
    sum_sim = sim_on_edges.sum(dim=1)      # [N]
    degree  = adj_matrix.sum(dim=1)        # [N]
    F_i = sum_sim / (degree + eps)
    
    # Mean F over the two groups, then the absolute gap (Eq. 10).
    mean_a = F_i[I_a].mean()
    mean_b = F_i[I_b].mean()
    loss = torch.clamp(torch.abs(mean_a - mean_b), min=0.0)
    return loss


def compute_lssa(X_n: torch.Tensor,
                 X_real_anom: torch.Tensor) -> torch.Tensor:
    """
    Symmetric Space Adjustment Loss (Eq. 11).
    
    Mean Euclidean distance between noisy pseudo-anomaly features (X_n)
    and the real anomaly features:
        L_ssa = (1 / N_a) * sum_i sqrt( sum_j ( X_n[i,j] - X_real[i,j] )^2 )
    
    Implementation note: |X_n| and |X_real_anom| can differ. We pair each
    pseudo-anomaly with a randomly sampled real anomaly (with replacement)
    so the loss is well-defined for arbitrary batch sizes.
    
    Args:
        X_n:          [N_a, d] noisy pseudo-anomaly features.
        X_real_anom:  [N_b, d] features of real anomalies in the batch.
    
    Returns:
        Scalar tensor: the loss value.
    """
    if X_n.numel() == 0 or X_real_anom.numel() == 0:
        return X_n.new_zeros(())
    
    # Pair each pseudo-anomaly with a sampled real anomaly.
    n_a = X_n.shape[0]
    n_b = X_real_anom.shape[0]
    idx = torch.randint(0, n_b, (n_a,), device=X_n.device)
    paired = X_real_anom[idx]
    
    # Euclidean distance per pair, averaged (Eq. 11).
    dist = torch.sqrt(((X_n - paired) ** 2).sum(dim=1) + 1e-8)
    return dist.mean()


class BalancedBiEGCNLoss(nn.Module):
    """
    Combined loss (Eq. 13):
        L = L_bce + l * L_ada + (1 - l) * L_ssa
    
    Args:
        l_weight:      Hyperparameter l. Paper-optimal value is 0.4.
        class_weights: [2] tensor of class weights for BCE.
    """
    
    def __init__(self, l_weight: float = 0.4,
                 class_weights: torch.Tensor = None):
        super().__init__()
        assert 0.0 <= l_weight <= 1.0, "l_weight must be in [0, 1]"
        self.l_weight = l_weight
        if class_weights is None:
            class_weights = torch.tensor([1.0, 1.0])
        # Register as buffer so it moves with the module to device.
        self.register_buffer("class_weights", class_weights)
    
    def forward(self,
                csct_output: dict,
                adj_matrix: torch.Tensor,
                X_input: torch.Tensor,
                labels: torch.Tensor,
                train_mask: torch.Tensor) -> dict:
        """
        Compute all three losses + the combined total (Eq. 13).
        
        Args:
            csct_output: dict from CSCT.forward() containing logits, I_a, I_b,
                         X_n, X_aa, X_c.
            adj_matrix:  [N, N] adjacency matrix for the current timestep.
            X_input:     [N, d] features that went into CSCT (the Bi-EvolveGCN
                         output for this timestep). Used to look up real-anomaly
                         feature vectors for L_ssa.
            labels:      [N] integer labels {-1, 0, 1}.
            train_mask:  [N] boolean mask of nodes to include in BCE.
        
        Returns:
            dict with keys: total, bce, ada, ssa.
            'total' has grad; the others are detached for logging.
        """
        # L_bce: weighted classification loss.
        l_bce = compute_lbce(
            csct_output["logits"], labels, train_mask, self.class_weights
        )
        
        # L_ada: aggregation-degree gap between pseudo and real anomalies.
        l_ada = compute_lada(
            csct_output["X_c"],
            adj_matrix,
            csct_output["I_a"],
            csct_output["I_b"],
        )
        
        # L_ssa: feature-space distance between noisy pseudo and real anomalies.
        X_real_anom = X_input[csct_output["I_b"]]
        l_ssa = compute_lssa(csct_output["X_n"], X_real_anom)
        
        # Equation 13: total loss with l_weight = 0.4 (paper-optimal).
        total = l_bce + self.l_weight * l_ada + (1.0 - self.l_weight) * l_ssa
        
        return {
            "total": total,
            "bce":   l_bce.detach(),
            "ada":   l_ada.detach(),
            "ssa":   l_ssa.detach(),
        }