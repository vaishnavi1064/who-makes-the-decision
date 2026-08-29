# P3 — Evaluation Results: Does wallet-graph investigation recover hard cases?

**Branch:** `main` @ `6774465` (code and data). Every number below cites the
script, command, and data file that produced it, with re-run instructions. This is an
evaluation (designed to falsify), not a demonstration.

> **Provenance status (read this first).** The recovery and false-positive headline numbers are
> now from the **post-fix re-run completed 2026-08-22 / 2026-08-23**, executed under commit
> `6774465` (the Problem-1 depth-enforcement fix). Both arms of that comparison ran on
> matched code, so recovery and false-positive rates are directly comparable:
> `results/recovery_postfix.json` (40 hard illicit cases, complete) and `results/fp_postfix.json`
> (80 ground-truth-licit controls, complete). `results/p3_metrics_final.json` has been regenerated
> against `recovery_postfix.json`.
>
> Pre-fix numbers from `results/recovery_results.json` and `results/recovery_results_override.json`
> are retained **only** where a labelled before/after comparison is informative. Two sections
> are still pre-fix and are labelled as such inline: the synthetic typology probe (§3.2,
> `results/synthetic_results.json`) and the adversarial verifier (§6,
> `results/verifier_results.json`, whose inputs are the *old* recovery file). Do not read those
> two as describing the current pipeline.

---

## 1. Objective

**Falsifiable core claim under test:** *"Adding a wallet-graph ReAct investigation to
Agent 2 recovers illicit transactions that tx-only scoring clears."*

Operationalized: on transactions Agent 1 scores low but whose linked wallet is
ground-truth illicit, does the full investigator flag more of them than a tx-only
baseline? If the recovery rate is ≈ the baseline, the claim is falsified **as currently
built**.

---

## 2. Benchmarks

### 2.1 Hard-case set — `evaluation/builders/build_hard_case_set.py` → `data/hard_cases.json`
```
python -m evaluation.builders.build_hard_case_set            # threshold 0.5, excludes ts>=43
```
- **1,146 hard cases**: low tx-score (`tx_scores[tx] < 0.5`) AND ≥1 linked wallet is
  ground-truth illicit (`actor_data.y[w] == 0`).
- Split: **968 `walletgat_caught=True`** (a linked illicit wallet also scores ≥0.5 in
  WalletGAT) / **178 `walletgat_caught=False`** (WalletGAT also missed it).
- **Anti-circularity:** "illicit wallet" is defined from `actor_data.y` (Elliptic++ actor
  ground truth), **never** from `wallet_scores.json` (WalletGAT model output). Verified:
  `actor_data.y==0` polarity confirmed 3 ways (class_weights `[9.13,0.53]`; WalletGAT mean
  P(illicit) `y==0`=0.81 vs `y==1`=0.11; matches the tx convention).

### 2.2 Synthetic typologies — `evaluation/synthetic/synthetic_typologies.py` → 30 planted patterns
```
python -m evaluation.synthetic.synthetic_typologies           # 30 roots; python -m pytest evaluation/synthetic/test_synthetic_typologies.py
```
- **30 gold-by-construction planted patterns**: 10 peel-chain, 10 layering, 10 structuring.
- **Scope (honest):** this probes the *investigator* on *planted* patterns injected via the
  `graph_tools` DI hook (`evaluation/synthetic/synthetic_overlay.py`). It is **NOT** a benchmark of detection on
  real-world Elliptic peel chains. Results generalize to "how the agent handles a clean,
  unambiguous planted signal," not to field performance.
- **`surfaced=100%` is BY CONSTRUCTION, not a finding:** planted wallet scores are 0.60–0.99
  and the pre-gate threshold is `SURFACED_SCORE = 0.6`, so any surfaced planted wallet clears
  the bar by design. The informative variable is *detection* and *which tools fired*, never
  "surfaced."
- **Structuring is the WEAKER proxy:** its canonical signal (many deposits just below a
  reporting threshold) is dollar-based; Elliptic has no amount field, so it is proxied by
  sibling-count + shared-timestep + repeated-wallet reuse. Peel and layering map more
  faithfully; structuring results carry lower evidential weight.

---

## 3. Results

### 3.1 Recovery — `evaluation/builders/build_recovery_experiment.py`
```
python -m evaluation.builders.build_recovery_experiment      # 40 hard cases, 20/stratum, seed 42; 2 arms/case
```

Three committed runs. Label them by commit, not by a policy field; the two pre-fix files carry
no policy field.

**(a) POST-FIX HEADLINE (current)**, `results/recovery_postfix.json`, re-run 2026-08-22 under
`6774465` with depth enforcement active:

| Group | Full investigation (Arm A) | tx-only single-pass (Arm B) |
|---|---|---|
| Overall | **31 / 40 (78%)** | **0 / 40** |
| `walletgat_caught=True` | **19 / 20 (95%)** | 0 / 20 |
| `walletgat_caught=False` | **12 / 20 (60%)** | 0 / 20 |

- `metrics.overall`: `delta_recovered +31`, `recovered_by_investigation_only 31`, `lost 0`.
- Cost: **4.88 tool calls per case** on average (computed from `n_tool_calls` across the 40
  Arm-A records). Stop reasons: `tool_budget_exhausted` 35, `controller_failure` 3,
  `step_limit_reached` 2.
- Depth coverage, the thing the fix was for: `wallet_history` **40/40 (100%)**, `trace_flow`
  **36/40 (90%)**, cases that drilled with neither tool (shallow stop) **0/40**.
- `graph_override_fired` = **31/40 (78%)**, exactly the set of recoveries. As pre-fix, every
  recovery is the deterministic override; the reasoner still recovers none on its own judgment.
- `node_163999` is a **genuine recovery this run**: `verdict=violation_possible`,
  `max_wallet_illicit=0.989`, `graph_override_fired=true`, `stop_reason=tool_budget_exhausted`.
  The pre-fix exclusion note for this case no longer applies, because `6774465` removed the
  `_fallback` early return that had short-circuited it.
- **One transport artifact remains, now a different case.** `node_919` Arm A is
  `verdict=insufficient_evidence`, `recovered=false`, reasoning
  `"Reasoner error: failed to produce valid JSON after 2 attempts."` It is counted as a miss, so
  it depresses rather than inflates the headline. Excluding it gives 31/39 (79%). Reported as
  31/40 with this note attached.

**(b) Pre-override (before/after reference)**, `results/recovery_results.json` (no `graph_override`
in the code yet):

| Group | Full investigation (Arm A) | tx-only single-pass (Arm B) |
|---|---|---|
| Overall | **0 / 40** | **1 / 40** |
| `walletgat_caught=True` | 0 / 20 | 1 / 20 |
| `walletgat_caught=False` | 0 / 20 | 0 / 20 |

The full investigation recovered **fewer** hard cases than the tx-only baseline (0 vs 1).
**The core claim (§1) is falsified for the pre-override pipeline.** The one baseline "recovery"
is a single-pass flag in the caught=True stratum, not the investigator.

**(c) Single-wallet-0.90 override, pre-depth-fix (before/after reference)** — `results/recovery_results_override.json` (Problem-2 fix,
graph-evidence override upgrading a clear verdict when max linked-wallet illicit_score ≥ 0.90;
the implicit single-wallet rule, before `6774465` renamed/wrapped it):

| Group | Full investigation (Arm A) | tx-only single-pass (Arm B) |
|---|---|---|
| Overall | **18 / 40** (45%) — see exclusion below | **1 / 40** |
| `walletgat_caught=True` | 16 / 20 (80%) | 1 / 20 |
| `walletgat_caught=False` | 2 / 20 (10%) | 0 / 20 |

- `metrics.overall`: `delta_recovered +17`, `recovered_by_investigation_only 17`, `lost 0`.
- Per-record: `graph_override_fired` = **18 true / 22 false**. All 18 recoveries came from the
  override, **none** from the reasoner's own judgment.
- **Exclude `node_163999` from the denominator.** In `recovery_results_override.json` it is
  `verdict=insufficient_evidence`, `max_wallet_illicit=null`, `stop_reason=controller_failure`
  (reasoning: "Reasoner failed to produce valid JSON after 2 attempts") — an Ollama-timeout
  fallback, **not a genuine assessment**. Honest recovery is therefore **17 genuine
  investigation recoveries + 1 excluded transport artifact**, reported as 18/40 only with this
  note attached. (Note: `6774465` removed the `_fallback` early-return, so on a re-run this case
  would reach the graph assessment instead of short-circuiting — one reason the count may move.)

**Caveat on run (c), the override recovered without drilling.** On that pre-fix run Arm A's
`tools_used` coverage was `expand_counterparties` 40/40, `search_regulations` 24/40,
`cluster_membership` 5/40, `trace_flow` **1/40**, `wallet_history` **0/40**. So the 18 recoveries
fired on the wallet score visible in the *first-hop* `expand` observation, without deep
investigation.

**What the post-fix run changes, and what it does not.** Depth coverage moved from 0/40 and 1/40
to 40/40 and 36/40, so the "recovered without drilling" objection no longer applies to run (a):
the investigation genuinely drills now, and recovery rose from 18/40 to 31/40. What did *not*
change is the attribution: all 31 recoveries are still the deterministic override firing, and
the reasoner still contributes zero independent recoveries. So the post-fix result is evidence
that enforced depth surfaces more qualifying wallets, not evidence that the LLM integrates graph
evidence. Whether the surfaced signal *discriminates* is the false-positive question (§3.5), and
on matched code the answer is still no.

### 3.2 Synthetic — `evaluation/synthetic/run_synthetic_benchmark.py` → `results/synthetic_results.json`
```
python -m evaluation.synthetic.run_synthetic_benchmark --n-per 10 --out results/synthetic_results.json
```
> **PRE-FIX (2026-08-11), not re-run under `6774465`.** The 0/30 drill count below is the
> pre-depth-fix controller. Since the fix now forces `wallet_history` / `trace_flow`, this probe
> would very likely drill on a re-run, so read the table as the *before* state, not as current
> behaviour. Synthetic remains a probe of the control policy, not a detection benchmark.
| typology | surfaced | detected | drilled (wallet/trace/cluster fired) | gate_override fired |
|---|---|---|---|---|
| peel_chain | 10/10 | **0/10** | 0/10 | 0/10 |
| layering | 10/10 | **0/10** | 0/10 | 0/10 |
| structuring* | 10/10 | **0/10** | 0/10 | 0/10 |

*weaker proxy. Across all 30, `tools_used` was **uniformly `[expand_counterparties,
search_regulations]`** — 0/30 drilled, 0/30 gate overrides, max wallet score *reached* 0.66–0.89
(1-hop only; never traversed to the planted 0.99 wallets).

### 3.3 Disagreement taxonomy — `evaluation/analysis/run_p3_report.py` → `results/p3_report.json`
```
python -m evaluation.analysis.run_p3_report --input results/taxonomy_sample_assessments.json   # N=160
```
- agree_suspicious 76 · agree_clean 73 · **DISAGREE-B (A1 high, A2 clears) = 4** · **DISAGREE-C
  (A1 low, A2 flags) = 7**.
- Who-was-right (GT): DISAGREE-B → Agent 1 right 3, Agent 2 right 1; DISAGREE-C → Agent 2 right 7.

### 3.4 Faithfulness — `evaluation/analysis/run_p3_report.py` / `evaluation/analysis/citation_faithfulness.py`
```
python -m evaluation.analysis.run_p3_report --input results/taxonomy_sample_assessments.json
```
- **Survivor faithfulness 100%** (202/202 verified: 181 exact, 21 normalised).
- **Strip rate 23.1%** (37/160 assessments dropped ≥1 ungrounded citation; 40 of 242 proposed
  citations removed).
- Report the two together: survivor faithfulness is conditioned on the strip (survivorship
  artifact), never alone.
- Note: the entailment gate **did** fire 2/160 here (single-pass ts-38 high-score txs) — i.e.,
  the gate override is a real, exercised mechanism; it simply was **not** the mechanism that
  cleared the recovery hard cases (see §4).

### 3.5 False positives / discrimination — `results/fp_postfix.json`
```
python -m evaluation.builders.build_fp_experiment     # 80 GT-licit controls, 40/band, seed 42, Arm A only
```
**POST-FIX, COMPLETE: 80/80 collected**, re-run 2026-08-23 under `6774465`. Same investigation
path, same `InvestigationSummary` construction, and same depth enforcement as the recovery run in
§3.1(a), so the two rates are directly comparable. Every case here is ground-truth licit, so any
flag verdict is a false positive by construction.

| Cell | n | flagged (FP) | FP rate | override fired | LLM-only |
|---|---|---|---|---|---|
| HIGH_licit | 40 / 40 | 22 | **55%** | 22 (55%) | **0** |
| LOW_licit | 40 / 40 | 17 | **42.5%** | 17 (42.5%) | **0** |
| TOTAL | 80 / 80 | 39 | **48.75%** | 39 (48.75%) | **0** |

Summary block: `n_flagged 39`, `false_positive_rate 0.4875`, `n_override_fired 39`,
`override_fire_rate 0.4875`, `n_llm_only 0`.

**The finding, on matched code.** Recovery on hard illicit cases is **78%**; the false-positive
rate on licit controls is **48.75% overall and 55% in the HIGH band**. A signal that fires on
roughly half of innocent traffic while catching 78% of known-illicit traffic **does not
discriminate** at this threshold: it measures wallet proximity, and both licit and illicit
Bitcoin transactions sit near high-scoring wallets. This remains the central negative result, and
the complete run makes it stronger than the partial one did, not weaker.
- `n_override_fired` equals `n_flagged` in **every** cell, and `n_llm_only` is **0** everywhere.
  So on licit controls, *every* false positive is the deterministic override. The reasoner
  independently flagged zero licit cases. This is a change from the partial pre-fix run, where 9
  of 27 licit flags were LLM-only; false-positive cost is now attributable entirely to the
  override rule.
- Band dependence persists but has narrowed considerably: 55% HIGH vs 42.5% LOW post-fix, against
  40.0% vs 6.2% pre-fix. Enforced depth raises the fire rate most in the LOW band, because
  drilling reaches qualifying wallets that a first-hop-only investigation never saw. The
  override is now much less a proxy for the Agent 1 score band and much more a uniform
  wallet-proximity detector, which is precisely why it fails to separate the classes.

---

## 4. Diagnosis — TWO DISTINCT mechanisms (not collapsed)

The pre-fix 0/40 recovery and the 0/30 synthetic detection are **not the same failure**, and
neither is "one mechanism confirmed twice." Discriminated by `tools_used` + `gate_override`. Post-fix,
mechanism (1) is resolved and mechanism (2) is not, so the decomposition is what tells you *which*
part of the pipeline the re-run actually improved.

### (1) Control-policy failure (was dominant pre-fix, now addressed)
> **Status: FIXED AND RE-RUN (2026-08-22).** `6774465` converts investigation depth from a
> prompt suggestion into a controller invariant. On the post-fix recovery run
> (`results/recovery_postfix.json`) `wallet_history` coverage is **40/40**, `trace_flow` is
> **36/40**, and shallow stops are **0/40**, against 0/40 and 1/40 pre-fix. Recovery rose from
> 18/40 to 31/40. Mechanism (1) is therefore no longer the dominant unresolved failure; it is a
> resolved one, and the remaining gap is mechanism (2) plus the discrimination problem in §3.5.
> The pre-fix description below is retained as the before state.

Pre-fix, the bounded ReAct controller (`agent2_investigation/investigator.py`, commit **`49e3da4`**, P2) stopped
after `expand_counterparties` (plus at most one `search_regulations`) and **never drilled**,
never calling `wallet_history` / `trace_flow` / `cluster_membership`, so it never reached the
illicit wallets deeper than one hop. This failure is **upstream of the gate**.
- **Synthetic: 30/30** never drilled (`results/synthetic_results.json`).
- **Recovery: 28/40 (70%)** never drilled (`tools_used` in `results/recovery_results.json`:
  15× `[expand,search]`, 13× `[expand]` only).
- Example: `results/trace_16648.json` — tools `[expand ×4, search]`, a 0.926 wallet visible in the
  expand observation, **no drill**, verdict `no_clear_violation`, `gate_override=False`.

### (2) Evidence-integration failure (still open post-fix)
> **Status: STILL OPEN.** Post-fix, all 31 recoveries are the deterministic override and the
> reasoner contributes **zero** independent recoveries (§3.1a), so enforcing depth surfaced more
> evidence without making the reasoner act on it. The pre-fix analysis below still describes the
> live behaviour.

When the controller **does** drill and surfaces a high-illicit wallet, the verdict still clears.

**Note on the counts below: they are from the pre-fix run** (`results/recovery_results.json`, where
only 12/40 cases drilled at all), and are retained because that run is where the integration
failure can be isolated case by case, with drilled and non-drilled cases side by side in the same
data. They are not current coverage figures; post-fix coverage is 40/40 `wallet_history` and 36/40
`trace_flow` (§3.1a). Post-fix the same failure shows up differently, not as a per-case drill
count but as the reasoner contributing zero independent recoveries out of 31, with every recovery
attributable to the deterministic override.

- **Recovery: 12/40 (30%)** drilled and still 0 recovered (`results/recovery_results.json`:
  9× `[cluster_membership,expand,search]`, plus `trace_flow` variants).
- Example: `results/trace_140707.json` — tools include **`cluster_membership`**, a **0.98** wallet
  surfaced, verdict `no_clear_violation`.
- **Observed locus = the main reasoner, NOT the gate override.** `gate_override` fired in
  **neither** committed trace (`EVIDENCE GATE OVERRIDE` absent). The clearing is the main
  reasoning step returning `no_clear_violation` despite the graph evidence, because graph
  findings are injected as *non-citable* context: `_with_graph_evidence`
  (`agent2_investigation/investigator.py:510-521`) appends them to `inv.notes` labelled *"not law and not
  independently citable"*, and the reasoner requires a specifically-matching retrieved clause.
- **Structural (latent) compounding factor — the gate is blind to graph evidence.** The
  entailment gate (`agent2_investigation/reasoner.py`, commit **`0eec0ae`**, authored by me) builds its
  prompt from `transaction_features` only, never `inv.notes`:

  ```python
  # agent2_investigation/reasoner.py:238-243  _build_gate_prompt
  def _build_gate_prompt(inv, clauses):
      raw_features = {
          k: v for k, v in inv.transaction_features.items()
          if not any(m in k.lower() for m in _GATE_HIDDEN_FEATURE_MARKERS)   # :213
      }
      # ...builds from raw_features + clauses; inv.notes is NEVER read
  ```
  Contrast the **main** reasoner, which *does* read notes:
  ```python
  # agent2_investigation/reasoner.py:342-343  _format_investigation
  if inv.notes:
      lines += ["", f"Investigator notes: {inv.notes}"]
  ```
  So even if the gate engaged, it could not act on the wallet evidence — but in the observed
  traces the gate override never fired, so this is a latent second-order issue, not the
  observed cause. (Verified against `reasoner.py` on this branch.)

**Plainly: synthetic isolates mechanism (1) cleanly (0 drills by design of the default
controller). Recovery exhibits (1) as the majority plus a (2) minority. The two mechanisms are
distinct; they were not each "confirmed twice."**

> **Correction to an earlier framing:** `trace_16648` is a mechanism-**(1)** example (it never
> drilled), not mechanism-(2); only `trace_140707` (and the 12/40 drilled cases) evidence
> mechanism (2). And the gate's *deterministic override* was not observed clearing these hard
> cases (`gate_override=0` in both traces) — the main reasoner did.

---

## 5. Ownership (factual, not blame)

- **Entailment gate — mine** (`0eec0ae`, "de-anchor verdicts from GNN score"). It is behaving
  **as designed**: deliberately score-blind and clause-grounded. Its blindness to graph
  evidence (§4.2) is a design choice in tension with the dual-graph premise, not a defect.
- **ReAct controller — P2** (`49e3da4`, bounded investigation loop). Its stop policy
  (clears after `expand`) is behaving within its bounded design. Not a defect; a design tension
  the evaluation surfaced.

Both mechanisms are **design tensions this evaluation exposed**, not bugs.

---

## 6. Adversarial verifier (status, honest)

`evaluation/analysis/adversarial_verifier.py` is implemented, mechanism-validated offline, and **has a real committed
run**: `results/verifier_results.json` (last committed `6c12642`, 2026-08-11).

> **PRE-FIX, NOT YET RE-RUN AGAINST POST-FIX RECOVERY.** This run's inputs are the *old*
> `results/recovery_results.json`, not `results/recovery_postfix.json`. Its `investigator_verdict`
> values are the pre-fix ones (for example `node_13997`, `node_16041` and `node_16648` all appear
> as `no_clear_violation`, whereas all three recover post-fix). It therefore describes the
> pipeline **before** the depth fix and must not be read as a current result.

What the file actually reports, in its own GT-conditioned framing:
- `when_disagree`: n = 40, k = 40, rate = **1.0**, meaning `P(verdict wrong | verifier disagrees)`.
  On this input the verifier disagreed with every verdict and was right every time, but note the
  input was an all-illicit set on which the pre-fix pipeline cleared everything, so "the verdict
  is wrong" was true by construction for all 40. The rate is real but close to uninformative.
- `when_agree`: n = **0**, rate = `null`. `P(verdict correct | verifier agrees)`, the more
  interesting direction, is **unmeasured**, because the verifier never once agreed.
- `raw_agreement_rate_DO_NOT_HEADLINE`: **0.0**. Preserved with its original name. Raw agreement
  is not correctness, and two agents sharing a base model share bias, so this number must not be
  headlined either as a success or a failure.

We do **not** report any "40/40 agreement" figure as evidence about the current pipeline. Re-running
the verifier against `results/recovery_postfix.json`, where 31/40 verdicts are now flags rather than
clears, is the open item (see §8); that run would populate the `when_agree` cell for the first time.

---

## 7. Limitations

- Findings are **"as currently gated / as currently controlled"** — **not** "wallet evidence is
  useless." The evaluation shows the *present pipeline* does not convert surfaced wallet
  evidence into flags; it does not show the evidence lacks value.
- **n = 20 / stratum** (recovery) and **10 / typology** (synthetic) — small; directional, not
  tight.
- Synthetic patterns are **gold-by-construction probes**, not real Elliptic laundering;
  `surfaced=100%` is by construction (§2.2).
- **Structuring** is the weaker proxy (no amount field).
- Mechanism (2) is grounded in **2 committed traces** + the 12/40 `tools_used` split;
  `gate_override` is not persisted for the other 38 recovery cases.

---

## 8. Recommendations / future work (sequential)

1. **[P2 — controller] Make the controller drill into surfaced wallets** before it may finish.
   **Status: implemented in code (`6774465`), not yet run.** That commit forces a
   `wallet_history`/`trace_flow` call and reserves tool budget for depth. This targets
   mechanism (1), the *dominant* failure (30/30 synthetic, 28/40 recovery). **Re-run required**
   to confirm the effect and to get any post-fix recovery number — no data exists yet.
   *Note:* even his own (uncommitted) report shows this fix raised false positives (proximity
   still doesn't discriminate), so drilling deeper surfaces more wallet scores but does not
   solve §3.5. Confirm on re-run.
0. **[calibration — the real fix, next paper] Replace "trace succeeded" / "wallet ≥ 0.90" with
   calibrated behavioral anomalies** (fan-in/out, path depth, increasing path risk, rapid
   movement, amount-splitting). Proximity and topology-proximity signals do not separate licit
   from illicit on Elliptic++ (§3.5); the discriminating features (amounts, fine timestamps)
   are absent from the dataset. This is a dataset + feature-engineering effort, not a threshold
   tweak.
2. **[gate — mine] THEN revisit** whether an independent counterparty's ground-truth-style
   illicit status is *regulatory grounds* vs merely a *score* — i.e., whether `inv.notes`
   graph evidence should reach `_build_gate_prompt` / the reasoner's citable set. This needs a
   **principled justification** (is a known-illicit counterparty a citable fact?), not
   threshold tuning. Only meaningful *after* step 1, since today the gate rarely sees drilled
   evidence.
3. **Forced-drill experiment (future):** a clearly-labelled second condition — a controller
   scripted to call `wallet_history`/`cluster_membership` on the surfaced wallet before
   `search_regulations` — to isolate gate/reasoner behavior on *drilled* evidence. Warranted
   precisely because the default controller never produces drilled evidence to test (§3.2).
4. **Run the adversarial verifier** once Arm-A records persist `citations` (one-line change to
   `evaluation/builders/build_recovery_experiment.py._arm_record`), then report the GT-conditioned metric (§6).

---

## Re-run everything
```
python -m evaluation.builders.build_hard_case_set                                             # data/hard_cases.json
python -m evaluation.builders.build_recovery_experiment --out results/recovery_postfix.json      # post-fix headline (Ollama)
python -m evaluation.synthetic.run_synthetic_benchmark --n-per 10 --out results/synthetic_results.json   # (Ollama)
python -m evaluation.analysis.run_p3_report --input results/taxonomy_sample_assessments.json     # disagreement + faithfulness
python -m evaluation.analysis.metrics_harness                                                 # results/p3_metrics_final.json
python -m pytest evaluation/synthetic/test_synthetic_typologies.py evaluation/synthetic/test_synthetic_overlay.py -q # offline mechanism tests
```

> **`p3_metrics_final.json` has been regenerated and is current.** Its `sources.recovery` now
> points at `results/recovery_postfix.json` and it reports Arm A recovery = **31/40**
> (`delta_recovered: +31`). It is safe to cite for recovery. The earlier warning that it was
> stale and reported 0/40 applied to the pre-regeneration file and no longer holds.

## Still pre-fix, and what it would take to close them
Two artifacts have not been re-run under `6774465` and are labelled inline where they appear:
```
# synthetic typology probe (section 3.2), currently results/synthetic_results.json, pre-fix
python -m evaluation.synthetic.run_synthetic_benchmark --n-per 10 --out results/synthetic_postfix.json

# adversarial verifier (section 6), currently results/verifier_results.json, inputs are the OLD recovery file
python -m evaluation.analysis.adversarial_verifier --recovery results/recovery_postfix.json --out results/verifier_postfix.json
```
The synthetic re-run matters because that probe is what isolates mechanism (1) cleanly, and its
0-drill precondition is exactly what `6774465` changed. The verifier re-run matters because its
`when_agree` cell is currently unmeasured (n = 0) and post-fix there are 31 flags for it to
agree or disagree with.
