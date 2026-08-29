# Problem 1 Change and Evaluation Report

## Executive summary

Problem 1 was premature investigation stopping. On difficult cases, the ReAct
controller often called `expand_counterparties` and then stopped or searched law
without inspecting `wallet_history` or `trace_flow`. The illicit signal therefore
remained outside the evidence given to the reasoner.

The first fix converted investigation depth from a prompt suggestion into a
controller invariant. This raised hard-case recovery from **0/40 to 19/40**, and
`wallet_history` coverage from **0/40 to 40/40**. That version, however, recovered
cases using a wallet-score-only verdict override and never traced flow.

The second phase added flow requirements, structured evidence, and a multi-signal
override. The final 40-case run recovered **17/40 (42.5%)**, used
`wallet_history` on **40/40**, and used `trace_flow` on **34/40**. It provides
stronger evidence than the 19/40 version, but a paired licit-control replay found
that the current structural route is too permissive: policy false positives rose
rather than fell. Problem 1's depth failure is substantially fixed; calibration of
the final graph-evidence decision remains open.

## 1. Before the fix

### Observed behavior

The controller could treat the first-hop expansion as sufficient. Depth depended
mainly on the LLM following prompt text; there was no programmatic rule preventing
an early `finish`, repeated shallow expansion, or exhaustion of all calls before a
deep tool was used.

In the original 40 paired hard-case run:

| Measure | Before Problem 1 fix |
|---|---:|
| Full investigator recovered | 0/40 (0%) |
| Tx-only compliance baseline | 1/40 (2.5%) |
| `wallet_history` coverage | 0/40 |
| `trace_flow` coverage | 2/40 |

Source: `results/recovery_results.json`.

This established that the agent was not adding value over the single-pass
baseline because it usually failed to collect the evidence for which it existed.

## 2. Code changes

### 2.1 Depth policy and controller safeguards

File: `agent2_investigation/investigator.py`

- Lines 63-66 define the deep tools and explicitly exclude
  `cluster_membership` from satisfying depth by itself. Its proximity fields can
  be label-derived, so wallet history or flow is required.
- Lines 123-124 add `depth_score_threshold=0.50` and limit repeated
  counterparty expansions.
- Lines 295-423 compute missing evidence requirements before accepting
  `finish`, reserve tool capacity for required depth and legal grounding, and
  redirect premature stopping.
- Lines 372-379 redirect repeated `expand_counterparties` calls to a deep action.
- Lines 408-434 require law, depth, confidence, and—when applicable—flow before a
  confident stop is accepted.
- Lines 610-625 implement `_requires_deep_investigation()`. Depth is required for
  high root risk, observed graph risk, or an ambiguous low-confidence root with an
  available wallet path.
- Lines 627-654 implement `_requires_flow_investigation()` for flow-related named
  patterns, fan-out/fan-in, and ambiguous low-confidence wallet paths.
- Lines 656-657 implement the successful-flow check.
- Lines 714-736 select the highest-scoring discovered wallet for history and use
  `trace_flow` when no wallet path is available.
- Controller failures now fall back deterministically to graph discovery, missing
  depth, flow, or law instead of ending immediately.
- Lines 822-837 preserve machine-readable risk and graph counts when a large tool
  observation must be truncated.
- Lines 841-864 attach raw graph observations and a compact evidence summary to
  the reasoner input.

### 2.2 Structured schema

File: `agent2_investigation/schemas.py`

- Line 44 adds `graph_evidence_summary`, a compact label-free audit summary of
  which tools ran, whether the investigation progressed, the maximum observed
  model risk, and wallet/flow coverage.

### 2.3 Verdict policy

File: `agent2_investigation/reasoner.py`

- Lines 72-74 define the wallet threshold, evidence-score threshold, and policy
  version (`multi_signal_v1`).
- Lines 755-766 introduce transaction-score bands. Linked-wallet thresholds are
  0.90 for low-score roots, 0.95 for medium roots, and 0.98 for high roots.
- Lines 769-879 implement `_graph_evidence_assessment()` using model-produced
  wallet scores, flow strength, wallet-history strength, and the number of risky
  wallets. Ground-truth labels and proximity labels are ignored.
- Lines 993-1026 apply the graph override after the legal evidence gate and record
  full audit metadata.
- The graph policy still evaluates gathered evidence when the local LLM fails to
  return valid JSON; an LLM transport failure no longer erases completed tool
  work.
- `reason(..., graph_policy="multi_signal" | "off")` provides the ablation switch.

The current structural route is:

```text
max wallet score >= 0.70
AND successful flow evidence
AND at least two risky wallets
AND aggregate evidence score >= 0.65
```

Later evaluation shows that this route needs recalibration.

### 2.4 Evaluation and observability

- `evaluation/builders/build_recovery_experiment.py` adds `--rerun-shallow`, persists policy version,
  evidence score, evidence assessment, and depth/flow metadata.
- `evaluation/synthetic/run_synthetic_benchmark.py` adds `--graph-policy multi_signal|off` and persists
  graph-policy outcomes.
- `evaluation/analysis/metrics_harness.py` reports deep-tool, flow, shallow-stop, flow-missed, and
  graph-override rates.
- `agent2_investigation/tests/test_investigator.py` covers premature finish, budget reservation,
  controller failure, repeated expansion, low-confidence wallet paths, and the
  fact that cluster proximity alone cannot satisfy depth.
- `agent2_investigation/tests/test_graph_evidence_policy.py` covers wallet-only rejection,
  wallet-plus-flow eligibility, the structural route, score bands, nested wallet
  history, and exclusion of ground-truth/proximity fields.

Final automated test result: **46 passed in 5.71 seconds**.

## 3. Evaluation results

### 3.1 Evolution on the same 40 hard illicit cases

| Version | Investigator recovery | Tx-only baseline | Wallet history | Flow trace |
|---|---:|---:|---:|---:|
| Before Problem 1 fix | 0/40 (0%) | 1/40 (2.5%) | 0/40 | 2/40 |
| First depth fix + wallet-only override | 19/40 (47.5%) | 1/40 (2.5%) | 40/40 | 0/40 |
| Final multi-signal version | **17/40 (42.5%)** | **1/40 (2.5%)** | **40/40** | **34/40** |

Sources:

- `results/recovery_results.json`
- `data/recovery_results_problem1_fix_v3.json`
- `data/recovery_results_multisignal.json`

The final run improved over the original by **17 cases / 42.5 percentage points**.
It recovered two fewer cases than the wallet-only version, consistent with a more
selective evidence rule.

### 3.2 Final 40-case breakdown

| Stratum | Investigator | Baseline | Delta |
|---|---:|---:|---:|
| WalletGAT caught | 13/20 (65%) | 1/20 (5%) | +60 points |
| WalletGAT missed | 4/20 (20%) | 0/20 (0%) | +20 points |
| Overall | **17/40 (42.5%)** | **1/40 (2.5%)** | **+40 points** |

Additional findings:

- Every case progressed to `wallet_history`; shallow-stop count was 0/40.
- `trace_flow` ran in 34/40.
- Four cases required flow but missed it because of step/tool exhaustion. All four
  were missed verdicts.
- All 17 positive verdicts came from the graph-evidence override, not the legal
  reasoner alone.
- Sixteen of the 17 `violation_possible` results were routed as `clear`, exposing
  a separate downstream router mismatch.

### 3.3 Synthetic typology benchmark

Before the multi-signal verdict change, graph tools surfaced all 30 planted
patterns but the post-gate verdict detected none. With the final policy:

| Typology | Surfaced | Detected |
|---|---:|---:|
| Peel chain | 10/10 | 3/10 |
| Layering | 10/10 | 10/10 |
| Structuring | 10/10 | 10/10 |
| Overall | **30/30** | **23/30 (76.7%)** |

Sources:

- `data/synthetic_results_problem1_fix.json`
- `data/synthetic_multisignal_results.json`

This shows strong sensitivity to multi-wallet flow structures but weaker peel-chain
recall under the stricter policy.

## 4. False-positive investigation

The earlier old-policy full-pipeline control run contained 72 licit transactions:

- 27/72 were flagged overall: 37.5% FPR.
- The wallet-only override fired on 18/72: 25% override fire rate.
- Nine additional false positives were LLM-only, so the old override was not the
  only source of errors.

Source: `results/fp_licit_override.json`. This historical run used shallower and
stochastic tool paths, so it is not directly comparable to the final policy.

To isolate the rules, both policies were replayed on identical deterministic
evidence for every transaction:

```text
expand_counterparties
-> highest-risk wallet_history
-> two-hop trace_flow in both directions
```

### Paired fixed-evidence comparison

| Cohort | Old wallet-only | Current multi-signal |
|---|---:|---:|
| Hard illicit recovery | 31/40 (77.5%) | **35/40 (87.5%)** |
| Low-score licit false positives | 9/32 (28.1%) | **14/32 (43.8%)** |
| High-score licit false positives | 30/40 (75%) | **38/40 (95%)** |
| All licit false positives | 39/72 (54.2%) | **52/72 (72.2%)** |

Against the comparable low-score licit controls, balanced precision declined from
77.5% to 71.4%. The current policy therefore gains recall but does **not** retain
similar recovery while reducing false positives.

The cause is the structural route. A successful two-hop trace and multiple wallets
above 0.70 are common in both illicit and licit Bitcoin neighborhoods; these are
correlated graph-proximity signals, not independent behavioral corroboration.

## 5. Conclusions and remaining work

### What Problem 1 fixed successfully

- Depth is enforced in code rather than left to prompt compliance.
- Wallet-history coverage improved from 0/40 to 40/40.
- Flow coverage improved from 2/40 initially and 0/40 in the first fix to 34/40.
- Hard-case recovery improved from 0% to 42.5%.
- The trace now records why depth/flow was required and whether it completed.
- Ground-truth/proximity fields are excluded from the verdict policy.

### What remains unresolved

1. Reserve enough budget to complete required flow in the remaining 4/40 cases.
2. Replace “trace succeeded” with calibrated behavioral anomalies such as rapid
   movement, abnormal fan-in/fan-out, short holding time, increasing path risk, or
   amount-splitting behavior.
3. Remove or tighten the current `max>=0.70 + flow + two wallets` structural bypass.
4. Calibrate thresholds on separate illicit/licit development data, then report on
   a held-out test set.
5. Fix the router so `violation_possible` is not converted to `clear`.
6. Preserve both strict violation recall and operational escalation recall; do not
   improve recall by silently weakening legal grounding.

The correct overall conclusion is: **Problem 1's shallow-investigation failure is
substantially solved, and recovery improved materially. The current multi-signal
verdict rule still requires false-positive calibration before it can be claimed as
safer than the original wallet-only override.**
