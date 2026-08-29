"""
Smoke tests for the graph-tool suite (agent1_detection/tools.py) against the real
processed data — tx_data.pt / actor_data.pt / cross_links.pkl / id_maps.pkl.

Not mocked: these exercise the actual GraphStore so a broken cross-link
join or CSR adjacency bug shows up here, not in Person 2's investigator.
"""
import pytest

from agent1_detection.graph_store import GraphStore
from agent1_detection.tools import (
    cluster_membership,
    expand_counterparties,
    trace_flow,
    wallet_history,
)


@pytest.fixture(scope="module")
def store():
    return GraphStore()


@pytest.fixture(scope="module")
def sample_tx_idx(store):
    """First illicit tx with upstream, downstream, and >=1 linked wallet."""
    illicit_idx = (store.tx_data.y == 0).nonzero().flatten().tolist()
    for idx in illicit_idx:
        if store.tx_upstream(idx) and store.tx_downstream(idx) and store.linked_wallets(idx):
            return idx
    pytest.skip("no illicit tx with upstream+downstream+wallet links found")


@pytest.fixture(scope="module")
def sample_wallet_address(store, sample_tx_idx):
    wallet_idx = store.linked_wallets(sample_tx_idx)[0]
    return store.idx_to_addr[wallet_idx]


# ---------- id resolution ----------

def test_resolve_tx_idx_node_format(store, sample_tx_idx):
    assert store.resolve_tx_idx(f"node_{sample_tx_idx}") == sample_tx_idx


def test_resolve_tx_idx_real_txid_format(store, sample_tx_idx):
    real_tx_id = next(k for k, v in store.tx_id_map.items() if v == sample_tx_idx)
    assert store.resolve_tx_idx(str(real_tx_id)) == sample_tx_idx


def test_resolve_tx_idx_unknown_raises(store):
    with pytest.raises(ValueError):
        store.resolve_tx_idx("not_a_real_id")


def test_resolve_wallet_idx_unknown_raises(store):
    with pytest.raises(ValueError):
        store.resolve_wallet_idx("not_a_real_address")


# ---------- expand_counterparties ----------

def test_expand_counterparties_shape(store, sample_tx_idx):
    tx_id = store.tx_node_id(sample_tx_idx)
    result = expand_counterparties(tx_id, store=store)

    assert result.transaction_id == tx_id
    assert len(result.upstream_transactions) > 0
    assert len(result.downstream_transactions) > 0
    assert len(result.linked_wallets) > 0
    # every upstream tx must actually have a forward edge into sample_tx_idx
    upstream_idx = {store.resolve_tx_idx(t.transaction_id) for t in result.upstream_transactions}
    assert upstream_idx == set(store.tx_upstream(sample_tx_idx))


def test_expand_counterparties_data_quality_reflects_all_nodes(store, sample_tx_idx):
    tx_id = store.tx_node_id(sample_tx_idx)
    result = expand_counterparties(tx_id, store=store)
    all_idx = (
        [sample_tx_idx]
        + [store.resolve_tx_idx(t.transaction_id) for t in result.upstream_transactions]
        + [store.resolve_tx_idx(t.transaction_id) for t in result.downstream_transactions]
    )
    expected = all(store.tx_score(i) is not None for i in all_idx)
    assert result.data_quality.tx_score_available == expected


# ---------- wallet_history ----------

def test_wallet_history_shape(store, sample_wallet_address):
    result = wallet_history(sample_wallet_address, store=store)
    assert result.address == sample_wallet_address
    assert result.true_label in ("illicit", "licit", "unknown")
    assert result.activity.n_linked_transactions == len(result.linked_transactions)
    assert len(result.activity.raw_features) > 0


# ---------- trace_flow ----------

def test_trace_flow_respects_k_hops(store, sample_tx_idx):
    tx_id = store.tx_node_id(sample_tx_idx)
    result = trace_flow(tx_id, k_hops=2, direction="both", store=store)
    assert result.root_transaction_id == tx_id
    assert len(result.hops) <= 2
    assert [h.hop_index for h in result.hops] == sorted(h.hop_index for h in result.hops)


def test_trace_flow_more_hops_never_shrinks_reach(store, sample_tx_idx):
    tx_id = store.tx_node_id(sample_tx_idx)
    shallow = trace_flow(tx_id, k_hops=1, direction="both", store=store)
    deep = trace_flow(tx_id, k_hops=2, direction="both", store=store)
    n_shallow = sum(len(h.transactions) for h in shallow.hops)
    n_deep = sum(len(h.transactions) for h in deep.hops)
    assert n_deep >= n_shallow


def test_trace_flow_rejects_invalid_k_hops(store, sample_tx_idx):
    with pytest.raises(ValueError):
        trace_flow(store.tx_node_id(sample_tx_idx), k_hops=0, store=store)


# ---------- cluster_membership ----------

def test_cluster_membership_known_illicit_wallet(store):
    illicit_wallet_idx = (store.actor_data.y == 0).nonzero().flatten()[0].item()
    address = store.idx_to_addr[illicit_wallet_idx]
    result = cluster_membership(address, store=store)
    assert result.true_label == "illicit"
    assert result.proximity_signal == "known_illicit"


def test_cluster_membership_fraction_is_none_if_no_labeled_neighbors(store):
    # find an unknown wallet with zero labeled neighbors, if one exists
    for idx in range(store.n_wallets):
        if store.wallet_label(idx) != "unknown":
            continue
        neighbors = store.wallet_neighbors(idx)
        if neighbors and all(store.wallet_label(n) == "unknown" for n in neighbors):
            result = cluster_membership(store.idx_to_addr[idx], store=store)
            assert result.neighbor_illicit_fraction is None
            assert result.proximity_signal == "insufficient_data"
            return
    pytest.skip("no wallet with only-unknown neighbors found in a reasonable scan")
