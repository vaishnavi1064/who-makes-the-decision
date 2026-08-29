"""
Data pipeline for Elliptic++ dataset.
Processes both transaction and actor data into PyG-ready format
for ChronoWave-GNN, Balanced-BiEGCN, and GTCT models.
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
import os
import pickle

from src.config import (
    TXS_FEATURES, TXS_CLASSES, TXS_EDGELIST,
    WALLETS_FEATURES, WALLETS_CLASSES, ADDR_ADDR_EDGELIST,
    ADDR_TX_EDGELIST, TX_ADDR_EDGELIST,
    LABEL_MAP, TRAIN_TIMESTEPS, VAL_TIMESTEPS, TEST_TIMESTEPS,
    PROCESSED_DIR, RANDOM_SEED
)


# ============================================================
# Transaction Pipeline
# ============================================================

class TransactionPipeline:
    """Loads and processes the transaction graph for GNN training."""

    def __init__(self):
        self.id_map = {}        # txId -> consecutive index
        self.scaler = StandardScaler()
        self.data = None

    def run(self):
        """Full pipeline: load → process → build PyG data."""
        print("=" * 60)
        print("TRANSACTION PIPELINE")
        print("=" * 60)

        features_df, classes_df, edges_df = self._load_raw()
        self.data = self._build_pyg_data(features_df, classes_df, edges_df)
        self._print_summary()
        return self.data

    def _load_raw(self):
        """Load the 3 transaction CSV files."""
        print("\n[1/4] Loading raw CSVs...")

        features_df = pd.read_csv(TXS_FEATURES)
        print(f"  features: {features_df.shape}")

        classes_df = pd.read_csv(TXS_CLASSES)
        print(f"  classes:  {classes_df.shape}")

        edges_df = pd.read_csv(TXS_EDGELIST)
        print(f"  edges:    {edges_df.shape}")

        return features_df, classes_df, edges_df

    def _build_pyg_data(self, features_df, classes_df, edges_df):
        """Convert raw dataframes into a PyG Data object."""

        # --- step 1: build id mapping (txId -> 0..N-1) ---
        print("\n[2/4] Building ID mapping...")
        all_tx_ids = features_df["txId"].values
        self.id_map = {tx_id: idx for idx, tx_id in enumerate(all_tx_ids)}
        n_nodes = len(self.id_map)
        print(f"  {n_nodes} transaction nodes")

        # --- step 2: extract features and timesteps ---
        print("\n[3/4] Processing features...")
        time_steps = features_df["Time step"].values
        feature_cols = [c for c in features_df.columns if c not in ("txId", "Time step")]
        raw_features = features_df[feature_cols].values.astype(np.float32)

        # handle any NaN/inf
        raw_features = np.nan_to_num(raw_features, nan=0.0, posinf=0.0, neginf=0.0)

        # normalize
        features_normed = self.scaler.fit_transform(raw_features).astype(np.float32)
        print(f"  feature matrix: {features_normed.shape}")

        # --- step 3: process labels ---
        # merge classes onto feature ordering
        classes_merged = features_df[["txId"]].merge(classes_df, on="txId", how="left")
        labels = classes_merged["class"].map(LABEL_MAP).values

        # masks: only train/eval on labeled nodes (illicit=0, licit=1)
        labeled_mask = labels >= 0
        illicit_mask = labels == 0
        licit_mask = labels == 1
        print(f"  labeled: {labeled_mask.sum()} | illicit: {illicit_mask.sum()} | licit: {licit_mask.sum()}")

        # --- step 4: build edge index ---
        print("\n[4/4] Building graph...")

        # forward edges
        src_ids = edges_df.iloc[:, 0].values
        dst_ids = edges_df.iloc[:, 1].values

        # only keep edges where both nodes exist in our id_map
        valid = np.array([s in self.id_map and d in self.id_map for s, d in zip(src_ids, dst_ids)])
        src_mapped = np.array([self.id_map[s] for s, v in zip(src_ids, valid) if v])
        dst_mapped = np.array([self.id_map[d] for d, v in zip(dst_ids, valid) if v])

        edge_index = np.stack([src_mapped, dst_mapped], axis=0)
        print(f"  forward edges: {edge_index.shape[1]}")

        # bidirectional edges (needed for Balanced-BiEGCN)
        edge_index_bi = np.concatenate([
            edge_index,
            np.stack([dst_mapped, src_mapped], axis=0)
        ], axis=1)
        print(f"  bidirectional edges: {edge_index_bi.shape[1]}")

        # --- temporal train/val/test masks ---
        train_mask = np.isin(time_steps, TRAIN_TIMESTEPS) & labeled_mask
        val_mask = np.isin(time_steps, VAL_TIMESTEPS) & labeled_mask
        test_mask = np.isin(time_steps, TEST_TIMESTEPS) & labeled_mask

        print(f"  train: {train_mask.sum()} | val: {val_mask.sum()} | test: {test_mask.sum()}")

        # --- class weights (for handling imbalance) ---
        train_labels = labels[train_mask]
        n_illicit_train = (train_labels == 0).sum()
        n_licit_train = (train_labels == 1).sum()
        total_train = n_illicit_train + n_licit_train

        # inverse frequency weighting
        if n_illicit_train > 0 and n_licit_train > 0:
            w_illicit = total_train / (2 * n_illicit_train)
            w_licit = total_train / (2 * n_licit_train)
        else:
            w_illicit, w_licit = 1.0, 1.0

        class_weights = torch.tensor([w_illicit, w_licit], dtype=torch.float32)
        print(f"  class weights: illicit={w_illicit:.2f}, licit={w_licit:.2f}")

        # --- assemble PyG Data ---
        data = Data(
            x=torch.tensor(features_normed, dtype=torch.float32),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            y=torch.tensor(labels, dtype=torch.long),
            time_step=torch.tensor(time_steps, dtype=torch.long),
            train_mask=torch.tensor(train_mask, dtype=torch.bool),
            val_mask=torch.tensor(val_mask, dtype=torch.bool),
            test_mask=torch.tensor(test_mask, dtype=torch.bool),
            labeled_mask=torch.tensor(labeled_mask, dtype=torch.bool),
        )

        # extra attributes for specific models
        data.edge_index_bi = torch.tensor(edge_index_bi, dtype=torch.long)
        data.class_weights = class_weights
        data.num_features = features_normed.shape[1]
        data.num_classes = 2

        return data

    def _print_summary(self):
        d = self.data
        print(f"\n{'─' * 40}")
        print(f"Transaction graph ready:")
        print(f"  nodes: {d.x.shape[0]}, features: {d.x.shape[1]}")
        print(f"  edges: {d.edge_index.shape[1]} (fwd) / {d.edge_index_bi.shape[1]} (bi)")
        print(f"  classes: {d.num_classes}, weights: {d.class_weights.tolist()}")
        print(f"{'─' * 40}\n")


# ============================================================
# Actor (Wallet) Pipeline
# ============================================================

class ActorPipeline:
    """Loads and processes the actor/wallet graph for GNN training."""

    def __init__(self):
        self.addr_map = {}      # address string -> consecutive index
        self.scaler = StandardScaler()
        self.data = None

    def run(self):
        """Full pipeline: load → process → build PyG data."""
        print("=" * 60)
        print("ACTOR (WALLET) PIPELINE")
        print("=" * 60)

        features_df, classes_df, edges_df = self._load_raw()
        self.data = self._build_pyg_data(features_df, classes_df, edges_df)
        self._print_summary()
        return self.data

    def _load_raw(self):
        """Load actor CSV files."""
        print("\n[1/4] Loading raw CSVs...")

        features_df = pd.read_csv(WALLETS_FEATURES)
        print(f"  features: {features_df.shape}")

        classes_df = pd.read_csv(WALLETS_CLASSES)
        print(f"  classes:  {classes_df.shape}")

        edges_df = pd.read_csv(ADDR_ADDR_EDGELIST)
        print(f"  edges:    {edges_df.shape}")

        return features_df, classes_df, edges_df

    def _build_pyg_data(self, features_df, classes_df, edges_df):
        """Convert raw dataframes into a PyG Data object."""

        # --- step 1: aggregate features per address ---
        # wallets_features has multiple rows per address (one per timestep)
        # we aggregate with mean to get one feature vector per unique address
        print("\n[2/4] Aggregating wallet features across timesteps...")

        feature_cols = [c for c in features_df.columns if c not in ("address", "Time step")]

        # keep last timestep per address (most recent behavior)
        features_df_sorted = features_df.sort_values("Time step")
        latest_features = features_df_sorted.groupby("address").last().reset_index()

        # also compute mean features across all timesteps
        mean_features = features_df.groupby("address")[feature_cols].mean().reset_index()
        mean_features.columns = ["address"] + [f"{c}_mean" for c in feature_cols]

        # also compute std (captures behavioral variance over time)
        std_features = features_df.groupby("address")[feature_cols].std().fillna(0).reset_index()
        std_features.columns = ["address"] + [f"{c}_std" for c in feature_cols]

        # count how many timesteps each address appears in
        ts_count = features_df.groupby("address")["Time step"].agg(["count", "min", "max"]).reset_index()
        ts_count.columns = ["address", "ts_count", "ts_first", "ts_last"]

        # merge everything
        combined = latest_features.merge(mean_features, on="address")
        combined = combined.merge(std_features, on="address")
        combined = combined.merge(ts_count, on="address")

        unique_addresses = combined["address"].values
        n_nodes = len(unique_addresses)
        print(f"  {n_nodes} unique wallet addresses")

        # --- step 2: build address mapping ---
        print("\n[3/4] Processing features...")
        self.addr_map = {addr: idx for idx, addr in enumerate(unique_addresses)}

        # extract numerical features (drop address, keep everything else)
        num_cols = [c for c in combined.columns if c != "address"]
        raw_features = combined[num_cols].values.astype(np.float32)
        raw_features = np.nan_to_num(raw_features, nan=0.0, posinf=0.0, neginf=0.0)

        # get timestep for each address (latest one)
        time_steps = combined["Time step"].values.astype(int)

        # normalize
        features_normed = self.scaler.fit_transform(raw_features).astype(np.float32)
        print(f"  feature matrix: {features_normed.shape}")

        # --- step 3: process labels ---
        classes_mapped = pd.DataFrame({"address": unique_addresses})
        classes_mapped = classes_mapped.merge(classes_df, on="address", how="left")
        classes_mapped["class"] = classes_mapped["class"].fillna(3)  # missing = unknown
        labels = classes_mapped["class"].map(LABEL_MAP).values

        labeled_mask = labels >= 0
        illicit_mask = labels == 0
        licit_mask = labels == 1
        print(f"  labeled: {labeled_mask.sum()} | illicit: {illicit_mask.sum()} | licit: {licit_mask.sum()}")

        # --- step 4: build edge index ---
        print("\n[4/4] Building graph...")
        src_addrs = edges_df.iloc[:, 0].values
        dst_addrs = edges_df.iloc[:, 1].values

        # vectorized lookup — skip edges with unknown addresses
        src_indices = []
        dst_indices = []
        for s, d in zip(src_addrs, dst_addrs):
            if s in self.addr_map and d in self.addr_map:
                src_indices.append(self.addr_map[s])
                dst_indices.append(self.addr_map[d])

        src_mapped = np.array(src_indices)
        dst_mapped = np.array(dst_indices)

        edge_index = np.stack([src_mapped, dst_mapped], axis=0)
        print(f"  forward edges: {edge_index.shape[1]}")

        # bidirectional
        edge_index_bi = np.concatenate([
            edge_index,
            np.stack([dst_mapped, src_mapped], axis=0)
        ], axis=1)
        print(f"  bidirectional edges: {edge_index_bi.shape[1]}")

        # --- temporal masks ---
        train_mask = np.isin(time_steps, TRAIN_TIMESTEPS) & labeled_mask
        val_mask = np.isin(time_steps, VAL_TIMESTEPS) & labeled_mask
        test_mask = np.isin(time_steps, TEST_TIMESTEPS) & labeled_mask
        print(f"  train: {train_mask.sum()} | val: {val_mask.sum()} | test: {test_mask.sum()}")

        # --- class weights ---
        train_labels = labels[train_mask]
        n_illicit = (train_labels == 0).sum()
        n_licit = (train_labels == 1).sum()
        total = n_illicit + n_licit

        if n_illicit > 0 and n_licit > 0:
            w_illicit = total / (2 * n_illicit)
            w_licit = total / (2 * n_licit)
        else:
            w_illicit, w_licit = 1.0, 1.0

        class_weights = torch.tensor([w_illicit, w_licit], dtype=torch.float32)
        print(f"  class weights: illicit={w_illicit:.2f}, licit={w_licit:.2f}")

        # --- assemble PyG Data ---
        data = Data(
            x=torch.tensor(features_normed, dtype=torch.float32),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            y=torch.tensor(labels, dtype=torch.long),
            time_step=torch.tensor(time_steps, dtype=torch.long),
            train_mask=torch.tensor(train_mask, dtype=torch.bool),
            val_mask=torch.tensor(val_mask, dtype=torch.bool),
            test_mask=torch.tensor(test_mask, dtype=torch.bool),
            labeled_mask=torch.tensor(labeled_mask, dtype=torch.bool),
        )

        data.edge_index_bi = torch.tensor(edge_index_bi, dtype=torch.long)
        data.class_weights = class_weights
        data.num_features = features_normed.shape[1]
        data.num_classes = 2

        return data

    def _print_summary(self):
        d = self.data
        print(f"\n{'─' * 40}")
        print(f"Actor graph ready:")
        print(f"  nodes: {d.x.shape[0]}, features: {d.x.shape[1]}")
        print(f"  edges: {d.edge_index.shape[1]} (fwd) / {d.edge_index_bi.shape[1]} (bi)")
        print(f"  classes: {d.num_classes}, weights: {d.class_weights.tolist()}")
        print(f"{'─' * 40}\n")


# ============================================================
# Cross-level Linker (connects transactions <-> wallets)
# ============================================================

class CrossLevelLinker:
    """
    Builds the mapping between transaction nodes and wallet nodes.
    Used by the Investigation Agent to look up wallet risk scores
    for wallets involved in a flagged transaction.
    """

    def __init__(self, tx_id_map, addr_map):
        self.tx_id_map = tx_id_map    # txId -> tx node index
        self.addr_map = addr_map      # address -> addr node index

    def run(self):
        """Build tx->addr and addr->tx mappings."""
        print("=" * 60)
        print("CROSS-LEVEL LINKER")
        print("=" * 60)

        # addr -> tx: which addresses funded which transactions
        print("\nLoading AddrTx edges...")
        addr_tx_df = pd.read_csv(ADDR_TX_EDGELIST)
        print(f"  raw: {len(addr_tx_df)} links")

        # tx -> addr: which transactions paid which addresses
        print("Loading TxAddr edges...")
        tx_addr_df = pd.read_csv(TX_ADDR_EDGELIST)
        print(f"  raw: {len(tx_addr_df)} links")

        # build lookup: for each tx index, which wallet indices are involved?
        tx_to_wallets = {}
        wallet_to_txs = {}

        # input side: address -> transaction
        for _, row in addr_tx_df.iterrows():
            addr = row.iloc[0]
            tx_id = row.iloc[1]
            if tx_id in self.tx_id_map and addr in self.addr_map:
                tx_idx = self.tx_id_map[tx_id]
                addr_idx = self.addr_map[addr]
                tx_to_wallets.setdefault(tx_idx, set()).add(addr_idx)
                wallet_to_txs.setdefault(addr_idx, set()).add(tx_idx)

        # output side: transaction -> address
        for _, row in tx_addr_df.iterrows():
            tx_id = row.iloc[0]
            addr = row.iloc[1]
            if tx_id in self.tx_id_map and addr in self.addr_map:
                tx_idx = self.tx_id_map[tx_id]
                addr_idx = self.addr_map[addr]
                tx_to_wallets.setdefault(tx_idx, set()).add(addr_idx)
                wallet_to_txs.setdefault(addr_idx, set()).add(tx_idx)

        # convert sets to sorted lists for consistency
        tx_to_wallets = {k: sorted(v) for k, v in tx_to_wallets.items()}
        wallet_to_txs = {k: sorted(v) for k, v in wallet_to_txs.items()}

        print(f"\n  transactions linked to wallets: {len(tx_to_wallets)}")
        print(f"  wallets linked to transactions: {len(wallet_to_txs)}")
        print(f"{'─' * 40}\n")

        return tx_to_wallets, wallet_to_txs


# ============================================================
# Save / Load utilities
# ============================================================

def save_processed(tx_data, actor_data, tx_to_wallets, wallet_to_txs,
                   tx_pipeline, actor_pipeline):
    """Save all processed data to disk."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    torch.save(tx_data, os.path.join(PROCESSED_DIR, "tx_data.pt"))
    torch.save(actor_data, os.path.join(PROCESSED_DIR, "actor_data.pt"))

    with open(os.path.join(PROCESSED_DIR, "cross_links.pkl"), "wb") as f:
        pickle.dump({
            "tx_to_wallets": tx_to_wallets,
            "wallet_to_txs": wallet_to_txs,
        }, f)

    with open(os.path.join(PROCESSED_DIR, "id_maps.pkl"), "wb") as f:
        pickle.dump({
            "tx_id_map": tx_pipeline.id_map,
            "addr_map": actor_pipeline.addr_map,
        }, f)

    # save scalers for inference
    with open(os.path.join(PROCESSED_DIR, "scalers.pkl"), "wb") as f:
        pickle.dump({
            "tx_scaler": tx_pipeline.scaler,
            "actor_scaler": actor_pipeline.scaler,
        }, f)

    print(f"All processed data saved to {PROCESSED_DIR}/")


def load_processed():
    """Load pre-processed data from disk."""
    tx_data = torch.load(os.path.join(PROCESSED_DIR, "tx_data.pt"), weights_only=False)
    actor_data = torch.load(os.path.join(PROCESSED_DIR, "actor_data.pt"), weights_only=False)

    with open(os.path.join(PROCESSED_DIR, "cross_links.pkl"), "rb") as f:
        cross_links = pickle.load(f)

    with open(os.path.join(PROCESSED_DIR, "id_maps.pkl"), "rb") as f:
        id_maps = pickle.load(f)

    with open(os.path.join(PROCESSED_DIR, "scalers.pkl"), "rb") as f:
        scalers = pickle.load(f)

    return tx_data, actor_data, cross_links, id_maps, scalers


# ============================================================
# Entry point — run as `python -m pipeline.src.data.pipeline`
# ============================================================

if __name__ == "__main__":
    """
    Build and save all processed data from raw Elliptic++ CSVs.

    Expected raw files (configure paths in pipeline/src/config.py):
        dataset/raw/txs_features.csv
        dataset/raw/txs_classes.csv
        dataset/raw/txs_edgelist.csv
        dataset/raw/wallets_features.csv
        dataset/raw/wallets_classes.csv
        dataset/raw/AddrAddr_edgelist.csv
        dataset/raw/AddrTx_edgelist.csv
        dataset/raw/TxAddr_edgelist.csv

    Outputs (all written to outputs/):
        tx_data.pt       — transaction graph (required by Balanced-BiEGCN)
        actor_data.pt    — wallet/actor graph
        cross_links.pkl  — tx ↔ wallet linkage
        id_maps.pkl      — node index mappings
        scalers.pkl      — normalization parameters for inference
    """
    tx_pipeline    = TransactionPipeline()
    actor_pipeline = ActorPipeline()

    tx_data    = tx_pipeline.run()
    actor_data = actor_pipeline.run()

    linker = CrossLevelLinker(tx_pipeline.id_map, actor_pipeline.addr_map)
    tx_to_wallets, wallet_to_txs = linker.run()

    save_processed(tx_data, actor_data, tx_to_wallets, wallet_to_txs,
                   tx_pipeline, actor_pipeline)

    print("\nData pipeline complete.")
    print("  tx_data.pt is ready for Balanced-BiEGCN training and inference.")
