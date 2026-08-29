# Hard-Case Benchmark — Design

**Status:** design only (no code run to produce this doc). Data-viability questions are
**resolved**, not assumed — see §3.

## 1. Motivation

Agent 1 scores transactions from the *transaction* graph. It has no view of the *wallet
(actor)* graph. The hypothesis worth testing: **transactions Agent 1 under-scores, but whose
counterparty wallet is known-illicit, are exactly the cases the wallet-graph tools in P2's
ReAct investigator should rescue.** The hard-case benchmark measures that rescue rate on
real Elliptic++ data, using **independent ground truth** (not model output) to define
"illicit wallet" — otherwise the evaluation is circular.

## 2. Hard-case definition

A labeled transaction `tx` is a **hard case** iff:
1. **Agent 1 clears it**: `tx_scores[tx] < THRESHOLD` (low suspicion), AND
2. **A linked wallet is ground-truth illicit**: some `w ∈ cross_links["tx_to_wallets"][tx]`
   has `actor_data.y[w] == 0`.

The illicit-wallet fact comes **only** from `actor_data.y`, never from `wallet_scores.json`.

## 3. Data viability — CONFIRMED

### 3.1 Provenance
| File | Content | Role |
|---|---|---|
| `data/actor_data.pt` `.y` | 822,942 wallet labels — `{illicit(0): 14,266, licit(1): 251,088, unknown(-1): 557,588}` | **independent wallet GROUND TRUTH** |
| `data/wallet_scores.json` | 822,942 continuous scores (WalletGAT P(illicit)) | model output — **evaluation input only, never the label** |
| `data/cross_links.pkl` | `tx_to_wallets` (202,804 tx→wallet-idx), `wallet_to_txs` (822,942) | tx↔wallet linkage (integer indices) |
| `data/id_maps.pkl` | `tx_id_map` (raw→idx, 203,769), `addr_map` (address→idx, 822,942) | id resolution |
| `data/tx_scores.json` | 46,564 tx scores (Agent 1, labeled tx only) | Agent 1 suspicion |
| `data/tx_data.pt` `.y`/`.time_step` | 203,769 tx labels/timesteps | tx-level GT |

No Elliptic++ wallet-class CSV is present, and none is needed: `actor_data.y` already carries
the actor class label independent of any model.

### 3.2 (A) Wallet label polarity — CONFIRMED `y==0 = ILLICIT`
Three independent signals agree:
- **class_weights = `[9.13, 0.53]`** → heavy weight on class 0 (the minority/positive class).
- **WalletGAT P(illicit) by GT label**: `y==0` mean **0.8115** (median 0.972) vs `y==1` mean
  **0.1053** (median 0.0035). The illicit-probability model scores `y==0` wallets high →
  `y==0` is illicit.
- Matches the tx-level convention already used in code (`Y_ILLICIT = 0`).

### 3.3 (B) Index-space alignment — CONFIRMED
- `cross_links` wallet integers ∈ `[0, 822941]` and index `actor_data.y` directly; tx keys
  index `tx_data.y` (`[0, 203768]`).
- **End-to-end spot-check (a real hard case):**
  `tx 2686` → `tx_scores`=**0.1415** (low) → `cross_links["tx_to_wallets"][2686]` =
  `[419345, 522981, 544456]` → wallet `419345` → `actor_data.y[419345]`=**0 (GT illicit)**
  → `addr_map⁻¹` = `1FYDKL213eWxgDYN187znuJSgCcLTqyVir` → WalletGAT P(illicit)=0.962.

### 3.4 Candidate pool (labeled tx with low score + ≥1 GT-illicit linked wallet)
| THRESHOLD | hard cases |
|---|---|
| 0.3 | 1,229 |
| 0.5 | 1,374 |
| 0.7 | 1,548 |

Ample for a benchmark at any of these cuts.

## 4. Evaluation protocol

1. **Build the hard set** at a chosen THRESHOLD (default 0.5) using §2. Optionally cap/sample.
2. **Stratify** by tx-level label, because a hard case can be either:
   - tx GT illicit (`tx_data.y==0`) but under-scored — an Agent 1 miss; or
   - tx GT licit/unknown but linked to a GT-illicit wallet — pure wallet-context signal.
3. **Run the system two ways** on each hard case (needs Ollama — separate, later run):
   - **with** wallet tools (P2 investigator can call `wallet_history` etc.), and
   - **without** (tx-only ablation).
4. **Metric:** recall on the hard set = fraction the system flags (`violation_likely` /
   `violation_possible`). Report with vs without wallet tools; the lift is the headline.
   Because every hard case has a GT-illicit wallet, flagging is the correct action, so recall
   is well-defined and non-circular.

## 5. Anti-circularity & constraints (things to respect, already checked)

- **GT = `actor_data.y` only.** `wallet_scores.json` may be consumed by the model at
  inference, but must never define the hard-set label — that would grade the model on its
  own output.
- **Candidate pool is limited to the 46,564 labeled tx** that have Agent 1 scores in
  `tx_scores.json`; unlabeled tx (`tx_data.y==-1`) and unscored tx are out of scope.
- **Unknown wallets (`y==-1`, 68% of wallets) are excluded** from the illicit definition —
  only `y==0` counts as illicit.
- Polarity/alignment were verified on this exact data snapshot; re-verify if `actor_data.pt`,
  `cross_links.pkl`, or `id_maps.pkl` are regenerated.
