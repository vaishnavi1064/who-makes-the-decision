import os

# root of the project (two levels up from pipeline/src/)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "dataset", "raw")
PROCESSED_DIR = os.path.join(ROOT_DIR, "data")

# --- raw file paths ---

# transaction files
TXS_FEATURES = os.path.join(DATA_DIR, "txs_features.csv")
TXS_CLASSES = os.path.join(DATA_DIR, "txs_classes.csv")
TXS_EDGELIST = os.path.join(DATA_DIR, "txs_edgelist.csv")

# actor/wallet files
WALLETS_FEATURES = os.path.join(DATA_DIR, "wallets_features.csv")
WALLETS_CLASSES = os.path.join(DATA_DIR, "wallets_classes.csv")
ADDR_ADDR_EDGELIST = os.path.join(DATA_DIR, "AddrAddr_edgelist.csv")
ADDR_TX_EDGELIST = os.path.join(DATA_DIR, "AddrTx_edgelist.csv")
TX_ADDR_EDGELIST = os.path.join(DATA_DIR, "TxAddr_edgelist.csv")

# --- label mapping ---
# original: 1=illicit, 2=licit, 3=unknown
# we remap to: 0=illicit, 1=licit, -1=unknown
LABEL_MAP = {1: 0, 2: 1, 3: -1}

# --- temporal split ---
# 49 timesteps total, split roughly 70/15/15
TRAIN_TIMESTEPS = list(range(1, 35))   # steps 1-34
VAL_TIMESTEPS = list(range(35, 42))     # steps 35-41
TEST_TIMESTEPS = list(range(42, 50))    # steps 42-49

# --- processing ---
RANDOM_SEED = 42
