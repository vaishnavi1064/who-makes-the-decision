"""
P3 — Hard-case set construction
===============================
Pure data. NO Ollama/LLM — safe to run alongside the Agent 2 sample run.

Hard case (see docs/HARD_CASE_BENCHMARK_DESIGN.md):
    tx_scores[tx] < THRESHOLD           (Agent 1 clears it — low suspicion)
    AND >= 1 linked wallet has          (a ground-truth-illicit counterparty)
        actor_data.y[w] == 0
    AND timestep < 43                   (exclude post-shift unreliable region)

Wallet ground truth is actor_data.y (y==0 illicit / y==1 licit / y==-1 unknown),
CONFIRMED independent of WalletGAT. wallet_scores.json is model output and is
recorded for REFERENCE only — never used to define the label.

Strata:
    agent1_miss_tx_illicit  — tx itself is GT-illicit (tx_data.y==0) but under-scored
    wallet_context_signal   — tx is licit/unknown, yet a linked wallet is GT-illicit

Reads : data/tx_scores.json, data/cross_links.pkl, data/actor_data.pt,
        data/tx_data.pt, data/id_maps.pkl, data/wallet_scores.json
Writes: data/hard_cases.json

Usage:
    python -m evaluation.builders.build_hard_case_set
    python -m evaluation.builders.build_hard_case_set --threshold 0.3 --out data/hard_cases.json
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import torch

Y_ILLICIT = 0
Y_LICIT = 1
Y_UNKNOWN = -1
POST_SHIFT = 43
WALLETGAT_CUT = 0.5   # a wallet is "caught" by WalletGAT iff its score >= this

_LABEL_NAME = {Y_ILLICIT: "illicit", Y_LICIT: "licit", Y_UNKNOWN: "unknown"}


def load_inputs(data_dir: Path):
    tx_scores = json.loads((data_dir / "tx_scores.json").read_text())

    with open(data_dir / "cross_links.pkl", "rb") as f:
        cross = pickle.load(f)
    tx_to_wallets = cross["tx_to_wallets"]

    actor = torch.load(data_dir / "actor_data.pt", weights_only=False)
    wallet_y = actor.y.cpu().numpy()

    tx = torch.load(data_dir / "tx_data.pt", weights_only=False)
    tx_y = tx.y.cpu().numpy()
    tx_ts = tx.time_step.cpu().numpy()

    with open(data_dir / "id_maps.pkl", "rb") as f:
        id_maps = pickle.load(f)
    idx_to_addr = {v: k for k, v in id_maps["addr_map"].items()}

    wallet_scores = json.loads((data_dir / "wallet_scores.json").read_text())

    return tx_scores, tx_to_wallets, wallet_y, tx_y, tx_ts, idx_to_addr, wallet_scores


def build(tx_scores, tx_to_wallets, wallet_y, tx_y, tx_ts,
          idx_to_addr, wallet_scores, threshold: float):
    hard_cases = []
    excluded_post_shift = 0
    considered = 0

    for tx_key, raw_score in tx_scores.items():
        idx = int(tx_key)
        score = float(raw_score)
        if score >= threshold:
            continue                                   # Agent 1 did NOT clear it
        timestep = int(tx_ts[idx])
        if timestep >= POST_SHIFT:
            excluded_post_shift += 1                   # post-shift unreliable
            continue
        considered += 1

        linked = tx_to_wallets.get(idx, [])
        illicit_wallets = [w for w in linked if int(wallet_y[w]) == Y_ILLICIT]
        if not illicit_wallets:
            continue                                   # no GT-illicit counterparty

        ty = int(tx_y[idx])
        stratum = ("agent1_miss_tx_illicit" if ty == Y_ILLICIT
                   else "wallet_context_signal")

        illicit_wallet_records = [
            {
                "wallet_index": int(w),
                "address": idx_to_addr.get(int(w)),
                "walletgat_score": wallet_scores.get(str(int(w))),  # REFERENCE only
            }
            for w in illicit_wallets
        ]
        # WalletGAT would have flagged this case iff ANY GT-illicit linked wallet
        # scored >= WALLETGAT_CUT. False => the wallet model was also blind, so the
        # case is unrescuable via wallet score (only graph structure or GT could help).
        walletgat_caught = any(
            (r["walletgat_score"] is not None and r["walletgat_score"] >= WALLETGAT_CUT)
            for r in illicit_wallet_records
        )

        hard_cases.append({
            "tx_id": f"node_{idx}",
            "tx_index": idx,
            "tx_score": round(score, 6),
            "tx_true_label": _LABEL_NAME.get(ty, str(ty)),
            "timestep": timestep,
            "stratum": stratum,
            "walletgat_caught": walletgat_caught,
            "n_linked_wallets": len(linked),
            "n_illicit_linked_wallets": len(illicit_wallets),
            "illicit_linked_wallets": illicit_wallet_records,
        })

    meta = {"considered_low_score_preshift": considered,
            "excluded_post_shift": excluded_post_shift}
    return hard_cases, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="data/hard_cases.json")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    print("Loading inputs (tx_scores, cross_links, actor_data, tx_data, id_maps, "
          "wallet_scores) ...")
    inputs = load_inputs(data_dir)
    hard_cases, meta = build(*inputs, threshold=args.threshold)

    by_stratum = Counter(hc["stratum"] for hc in hard_cases)
    by_tx_label = Counter(hc["tx_true_label"] for hc in hard_cases)

    # stratum x walletgat_caught breakdown (recoverable-via-wallet-signal vs blind)
    strata = ("agent1_miss_tx_illicit", "wallet_context_signal")
    by_stratum_caught = {
        s: {
            "walletgat_caught": sum(1 for hc in hard_cases
                                    if hc["stratum"] == s and hc["walletgat_caught"]),
            "walletgat_missed": sum(1 for hc in hard_cases
                                    if hc["stratum"] == s and not hc["walletgat_caught"]),
        }
        for s in strata
    }
    caught_total = sum(1 for hc in hard_cases if hc["walletgat_caught"])
    missed_total = len(hard_cases) - caught_total

    out = {
        "threshold": args.threshold,
        "post_shift_excluded_timesteps": f">= {POST_SHIFT}",
        "wallet_gt_convention": "actor_data.y==0 illicit (confirmed)",
        "walletgat_caught_cut": WALLETGAT_CUT,
        "n_hard_cases": len(hard_cases),
        "by_stratum": dict(by_stratum),
        "by_tx_true_label": dict(by_tx_label),
        "walletgat_caught_total": caught_total,
        "walletgat_missed_total": missed_total,
        "by_stratum_walletgat_caught": by_stratum_caught,
        "meta": meta,
        "hard_cases": hard_cases,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\nHARD-CASE SET  (threshold={args.threshold}, excluding ts>={POST_SHIFT})")
    print(f"  low-score pre-shift tx considered : {meta['considered_low_score_preshift']}")
    print(f"  excluded (post-shift ts>={POST_SHIFT})        : {meta['excluded_post_shift']}")
    print(f"  HARD CASES (>=1 GT-illicit wallet) : {len(hard_cases)}")
    print("\n  by stratum")
    for s in strata:
        print(f"    {s:<26}: {by_stratum.get(s, 0)}")
    print("  by tx true label")
    for lab in ("illicit", "licit", "unknown"):
        if lab in by_tx_label:
            print(f"    {lab:<26}: {by_tx_label[lab]}")

    print(f"\n  by walletgat_caught (wallet score >= {WALLETGAT_CUT})")
    print(f"    {'':<26}  {'caught':>7} {'missed':>7}")
    for s in strata:
        b = by_stratum_caught[s]
        print(f"    {s:<26}: {b['walletgat_caught']:>7} {b['walletgat_missed']:>7}")
    print(f"    {'TOTAL':<26}: {caught_total:>7} {missed_total:>7}")
    print("    caught = recoverable via wallet score; "
          "missed = wallet model also blind (graph/GT only)")

    print(f"\n  Wrote -> {out_path}")


if __name__ == "__main__":
    main()
