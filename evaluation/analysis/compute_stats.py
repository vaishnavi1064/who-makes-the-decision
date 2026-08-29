"""Statistical rigor pass over the two committed post-fix experiment files.

Inputs (read-only, committed):
  results/recovery_postfix.json  -- 40 GT-illicit low-tx-score cases, paired arms A/B
  results/fp_postfix.json        -- 80 GT-licit controls, arm A only

Output:
  results/stats_summary.json

No numbers are hardcoded: every count is recomputed from the per-case records,
and cross-checked against the metrics block already stored in each file.
"""
import json
import math

import numpy as np
from scipy.stats import binomtest, chi2, norm

RNG = np.random.default_rng(20260826)
N_BOOT = 20000
Z = norm.ppf(0.975)


# ---------------------------------------------------------------- estimators
def wilson(k, n, z=Z):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def boot_prop(flags, n_boot=N_BOOT):
    """Percentile bootstrap CI for a proportion over a 0/1 vector."""
    a = np.asarray(flags, dtype=float)
    n = len(a)
    if n == 0:
        return (float("nan"), float("nan"))
    draws = RNG.choice(a, size=(n_boot, n), replace=True).mean(axis=1)
    return tuple(np.percentile(draws, [2.5, 97.5]))


def boot_diff(a_flags, b_flags, paired, n_boot=N_BOOT):
    """Percentile bootstrap CI for a rate difference.

    paired=True  -> resample case indices once, apply to both arms (same cases).
    paired=False -> resample the two samples independently.
    """
    a = np.asarray(a_flags, dtype=float)
    b = np.asarray(b_flags, dtype=float)
    if paired:
        assert len(a) == len(b)
        idx = RNG.integers(0, len(a), size=(n_boot, len(a)))
        draws = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    else:
        da = RNG.choice(a, size=(n_boot, len(a)), replace=True).mean(axis=1)
        db = RNG.choice(b, size=(n_boot, len(b)), replace=True).mean(axis=1)
        draws = da - db
    return tuple(np.percentile(draws, [2.5, 97.5]))


def lr_plus_ci(sens_k, sens_n, fp_k, fp_n, z=Z):
    """LR+ = sens / (1 - spec), with the standard log-normal CI.

    (1 - spec) is the false-positive rate on the licit controls.
    """
    sens = sens_k / sens_n
    fpr = fp_k / fp_n
    if fpr == 0 or sens == 0:
        return (float("inf") if fpr == 0 else 0.0, float("nan"), float("nan"))
    lr = sens / fpr
    se = math.sqrt((1 - sens) / (sens * sens_n) + (1 - fpr) / (fpr * fp_n))
    return (lr, lr * math.exp(-z * se), lr * math.exp(z * se))


def boot_lr_plus(sens_flags, fp_flags, n_boot=N_BOOT):
    """Bootstrap CI for LR+ (independent samples); non-finite draws dropped."""
    a = np.asarray(sens_flags, dtype=float)
    b = np.asarray(fp_flags, dtype=float)
    da = RNG.choice(a, size=(n_boot, len(a)), replace=True).mean(axis=1)
    db = RNG.choice(b, size=(n_boot, len(b)), replace=True).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = da / db
    draws = draws[np.isfinite(draws)]
    return tuple(np.percentile(draws, [2.5, 97.5]))


def fmt(p, lo, hi):
    return f"{p * 100:.1f}% [{lo * 100:.1f}, {hi * 100:.1f}]"


# ---------------------------------------------------------------- load + verify
rec = json.load(open("results/recovery_postfix.json", encoding="utf-8"))
fp = json.load(open("results/fp_postfix.json", encoding="utf-8"))

FLAG = set(rec["flag_verdicts"])  # ['violation_likely', 'violation_possible']
assert set(fp["flag_verdicts"]) == FLAG, "flag semantics differ between files"

# Arm A / Arm B escalation flags, recomputed from verdicts (not read off 'recovered').
a_flags, b_flags, a_override, caught = [], [], [], []
for r in rec["results"]:
    A, B = r["arm_A_full_investigation"], r["arm_B_singleshot_txonly"]
    a_flags.append(int(A["verdict"] in FLAG))
    b_flags.append(int(B["verdict"] in FLAG))
    a_override.append(int(bool(A.get("graph_override_fired"))))
    caught.append(bool(r["walletgat_caught"]))
    assert int(A["recovered"]) == a_flags[-1], r["tx_id"]
    assert int(B["recovered"]) == b_flags[-1], r["tx_id"]

# FP controls: every case is ground-truth licit, so any flag verdict is an FP.
fp_flags, fp_override, fp_band = [], [], []
for r in fp["results"]:
    A = r["arm_A_full_investigation"]
    fp_flags.append(int(A["verdict"] in FLAG))
    fp_override.append(int(bool(A.get("graph_override_fired"))))
    fp_band.append(r["band"])
    assert r["true_label"] == "licit", r["tx_id"]
    assert int(A["is_false_positive"]) == fp_flags[-1], r["tx_id"]

nA, kA = len(a_flags), sum(a_flags)
nB, kB = len(b_flags), sum(b_flags)
nF, kF = len(fp_flags), sum(fp_flags)

# cross-check against each file's own stored metrics block
assert (kA, nA) == (rec["metrics"]["overall"]["arm_A_full_investigation"]["recovered"],
                    rec["metrics"]["overall"]["n"])
assert kB == rec["metrics"]["overall"]["arm_B_singleshot_txonly"]["recovered"]
assert (kF, nF) == (fp["metrics"]["overall"]["n_flagged"], fp["metrics"]["overall"]["n"])

# ---------------------------------------------------------------- estimates
sens = kA / nA
fpr = kF / nF
spec = 1 - fpr
bal_acc = (sens + spec) / 2
risk_diff = sens - fpr

wA, wB, wF = wilson(kA, nA), wilson(kB, nB), wilson(kF, nF)
bA, bB, bF = boot_prop(a_flags), boot_prop(b_flags), boot_prop(fp_flags)
w_spec = wilson(nF - kF, nF)
b_spec = boot_prop([1 - x for x in fp_flags])

# balanced accuracy: bootstrap the two independent samples jointly
_da = RNG.choice(np.asarray(a_flags, float), size=(N_BOOT, nA), replace=True).mean(axis=1)
_db = RNG.choice(np.asarray(fp_flags, float), size=(N_BOOT, nF), replace=True).mean(axis=1)
b_bal = tuple(np.percentile((_da + (1 - _db)) / 2, [2.5, 97.5]))

b_rd = boot_diff(a_flags, fp_flags, paired=False)
lr, lr_lo, lr_hi = lr_plus_ci(kA, nA, kF, nF)
b_lr = boot_lr_plus(a_flags, fp_flags)

# paired A-vs-B: McNemar on the same 40 cases
b_disc = sum(1 for x, y in zip(a_flags, b_flags) if x == 1 and y == 0)  # A flags, B does not
c_disc = sum(1 for x, y in zip(a_flags, b_flags) if x == 0 and y == 1)  # B flags, A does not
n_disc = b_disc + c_disc
mc_exact = binomtest(b_disc, n_disc, 0.5).pvalue if n_disc else float("nan")
mc_chi2 = ((abs(b_disc - c_disc) - 1) ** 2) / n_disc if n_disc else float("nan")
mc_chi2_p = float(1 - chi2.cdf(mc_chi2, 1)) if n_disc else float("nan")
b_paired = boot_diff(a_flags, b_flags, paired=True)

# by-stratum / by-band breakdowns
strata = {}
for label, want in (("walletgat_caught", True), ("walletgat_missed", False)):
    sub = [f for f, c in zip(a_flags, caught) if c is want]
    strata[label] = {"n": len(sub), "k": sum(sub), "rate": sum(sub) / len(sub),
                     "wilson95": wilson(sum(sub), len(sub)), "boot95": boot_prop(sub)}

bands = {}
for band in sorted(set(fp_band)):
    sub = [f for f, bd in zip(fp_flags, fp_band) if bd == band]
    bands[band] = {"n": len(sub), "k": sum(sub), "rate": sum(sub) / len(sub),
                   "wilson95": wilson(sum(sub), len(sub)), "boot95": boot_prop(sub)}
hi = [f for f, bd in zip(fp_flags, fp_band) if bd == "HIGH_licit"]
lo = [f for f, bd in zip(fp_flags, fp_band) if bd == "LOW_licit"]
b_band = boot_diff(hi, lo, paired=False)

# override attribution
esc_no_override_A = sum(1 for f, o in zip(a_flags, a_override) if f and not o)
esc_no_override_F = sum(1 for f, o in zip(fp_flags, fp_override) if f and not o)

# ---------------------------------------------------------------- report
L = []


def p(s=""):
    L.append(s)
    print(s)


p("=" * 78)
p("TASK 1 - STATISTICAL RIGOR   (all counts recomputed from per-case records)")
p("=" * 78)
p(f"escalation flag set = {sorted(FLAG)}")
p(f"recovery_postfix.json : n={nA} GT-illicit low-tx-score cases, paired arms")
p(f"fp_postfix.json       : n={nF} GT-licit controls, arm A only")
p()
p("-- Escalation rates -------------------------------------------------------")
p(f"Arm A (full investigation)  {kA}/{nA}   Wilson {fmt(sens, *wA)}   boot {fmt(sens, *bA)}")
p(f"Arm B (single-shot tx-only) {kB}/{nB}    Wilson {fmt(kB / nB, *wB)}   boot {fmt(kB / nB, *bB)}")
p(f"  caught-by-WalletGAT   {strata['walletgat_caught']['k']}/{strata['walletgat_caught']['n']}"
  f"   Wilson {fmt(strata['walletgat_caught']['rate'], *strata['walletgat_caught']['wilson95'])}")
p(f"  missed-by-WalletGAT   {strata['walletgat_missed']['k']}/{strata['walletgat_missed']['n']}"
  f"   Wilson {fmt(strata['walletgat_missed']['rate'], *strata['walletgat_missed']['wilson95'])}")
p()
p("-- Paired A vs B (McNemar, same 40 cases) ---------------------------------")
p(f"discordant: b (A flag, B not) = {b_disc}   c (B flag, A not) = {c_disc}")
p(f"exact binomial p = {mc_exact:.3e}   |   chi2_cc = {mc_chi2:.3f}, p = {mc_chi2_p:.3e}")
p(f"paired rate difference = {(kA - kB) / nA * 100:.1f} pp"
  f"   boot 95% [{b_paired[0] * 100:.1f}, {b_paired[1] * 100:.1f}]")
p()
p("-- False positives on GT-licit controls -----------------------------------")
p(f"FP (firing) rate  {kF}/{nF}   Wilson {fmt(fpr, *wF)}   boot {fmt(fpr, *bF)}")
for bd, v in bands.items():
    p(f"  {bd:<12} {v['k']}/{v['n']}   Wilson {fmt(v['rate'], *v['wilson95'])}")
p(f"  HIGH - LOW band difference = "
  f"{(bands['HIGH_licit']['rate'] - bands['LOW_licit']['rate']) * 100:.1f} pp"
  f"   boot 95% [{b_band[0] * 100:.1f}, {b_band[1] * 100:.1f}]")
p()
p("-- Operational discrimination ---------------------------------------------")
p(f"sensitivity proxy (Arm A escalation) {sens * 100:.1f}%  [{wA[0] * 100:.1f}, {wA[1] * 100:.1f}]  (Wilson)")
p(f"false-positive rate                  {fpr * 100:.1f}%  [{wF[0] * 100:.1f}, {wF[1] * 100:.1f}]")
p(f"specificity                          {spec * 100:.1f}%  [{w_spec[0] * 100:.1f}, {w_spec[1] * 100:.1f}]")
p(f"balanced accuracy                    {bal_acc * 100:.1f}%  boot [{b_bal[0] * 100:.1f}, {b_bal[1] * 100:.1f}]")
p(f"risk difference (sens - FPR)         {risk_diff * 100:.1f} pp boot [{b_rd[0] * 100:.1f}, {b_rd[1] * 100:.1f}]")
p(f"LR+                                  {lr:.2f}   log-normal 95% [{lr_lo:.2f}, {lr_hi:.2f}]"
  f"   boot [{b_lr[0]:.2f}, {b_lr[1]:.2f}]")
p()
p("-- Override attribution ---------------------------------------------------")
p(f"Arm A escalations with override_fired=False : {esc_no_override_A} of {kA}")
p(f"FP flags with override_fired=False          : {esc_no_override_F} of {kF}")
p("=" * 78)

out = {
    "_provenance": {
        "generated_by": "evaluation/analysis/compute_stats.py",
        "inputs": ["results/recovery_postfix.json", "results/fp_postfix.json"],
        "escalation_flag_verdicts": sorted(FLAG),
        "n_bootstrap": N_BOOT,
        "bootstrap_seed": 20260826,
        "ci_method": "Wilson score (analytic) + percentile bootstrap",
        "note": ("counts recomputed from per-case verdicts and asserted equal to each "
                 "file's stored metrics block; framing is ESCALATION on a majority-licit pool"),
    },
    "arm_A_escalation": {"k": kA, "n": nA, "rate": sens, "wilson95": list(wA), "boot95": list(bA)},
    "arm_B_escalation": {"k": kB, "n": nB, "rate": kB / nB, "wilson95": list(wB), "boot95": list(bB)},
    "arm_A_by_stratum": {k: {**v, "wilson95": list(v["wilson95"]), "boot95": list(v["boot95"])}
                         for k, v in strata.items()},
    "mcnemar_A_vs_B": {
        "paired_n": nA, "b_A_flag_B_not": b_disc, "c_B_flag_A_not": c_disc,
        "n_discordant": n_disc, "exact_binomial_p": mc_exact,
        "chi2_continuity_corrected": mc_chi2, "chi2_p": mc_chi2_p,
        "paired_rate_difference": (kA - kB) / nA,
        "paired_rate_diff_boot95": list(b_paired),
    },
    "false_positive": {
        "k": kF, "n": nF, "rate": fpr, "wilson95": list(wF), "boot95": list(bF),
        "by_band": {k: {**v, "wilson95": list(v["wilson95"]), "boot95": list(v["boot95"])}
                    for k, v in bands.items()},
        "high_minus_low_boot95": list(b_band),
    },
    "operational_discrimination": {
        "sensitivity_proxy": sens, "sensitivity_wilson95": list(wA),
        "false_positive_rate": fpr, "fpr_wilson95": list(wF),
        "specificity": spec, "specificity_wilson95": list(w_spec),
        "specificity_boot95": list(b_spec),
        "balanced_accuracy": bal_acc, "balanced_accuracy_boot95": list(b_bal),
        "risk_difference": risk_diff, "risk_difference_boot95": list(b_rd),
        "lr_plus": lr, "lr_plus_lognormal95": [lr_lo, lr_hi], "lr_plus_boot95": list(b_lr),
    },
    "override_attribution": {
        "arm_A_escalations_without_override": esc_no_override_A,
        "arm_A_escalations_total": kA,
        "fp_flags_without_override": esc_no_override_F,
        "fp_flags_total": kF,
    },
    "console_report": L,
}
with open("results/stats_summary.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
print("\nwrote results/stats_summary.json")
