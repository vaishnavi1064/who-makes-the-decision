# Repository Reorganization Log

Branch: `repo-reorg` (created from `main` @ 45328a3)
Date: 2026-08-28

Every move below was performed with `git mv`, so file history is preserved and
every step is reversible. To reverse any single move, run `git mv` with the two
paths swapped. To reverse everything: `git checkout main`.

**Baseline before any change: 46 tests passed, 0 failed** (`python -m pytest -q`).

Environment note: the interpreter in this environment is **Python 3.14.0**, while
`SETUP_GUIDE.md` and the Balanced-BiEGCN README specify **Python 3.12.10**. The
baseline suite passes on 3.14 with deprecation warnings from `torch.jit.script`.
`pyproject.toml` declares `requires-python = ">=3.12"` to cover both.

---

## Phase 1 — Rename agent packages

| Old path | New path |
|---|---|
| `agent1/` (all 54 tracked files) | `agent1_detection/` |
| `agent2/` (all 23 tracked files) | `agent2_investigation/` |

Both were single `git mv` directory renames; git recorded all 77 files as pure
renames (R100), so `git log --follow` works on every one.

**Reference updates (Phase 1):** rewrote the module/path tokens `agent1` ->
`agent1_detection` and `agent2` -> `agent2_investigation` across all 99 tracked
`.py`/`.md`/`.txt` files, using a word-boundary, case-sensitive match with a
negative lookahead on `_`. That deliberately left untouched:
- prose "Agent 1" / "Agent 2" (68 occurrences in docs),
- `Agent1_2_Pipeline.pdf`,
- the pre-existing stale `agent2_compliance/` comments in
  `agent1_detection/wrapper.py` and `run_pipeline.py` (these refer to an old
  *project root* name, not the agent2 package — left as found).

Result JSONs were excluded from the rewrite; a scan confirmed none of them embed
`agent1/` or `agent2/` path strings.

**Phase 1 verification: 46/46 tests passed. 26/26 package smoke-imports OK.
15/15 root harness smoke-imports OK.**

---

## Phase 2 — `evaluation/` package for the root P3 harnesses

| Old path | New path |
|---|---|
| `build_hard_case_set.py` | `evaluation/builders/build_hard_case_set.py` |
| `build_recovery_experiment.py` | `evaluation/builders/build_recovery_experiment.py` |
| `build_fp_experiment.py` | `evaluation/builders/build_fp_experiment.py` |
| `build_taxonomy_sample.py` | `evaluation/builders/build_taxonomy_sample.py` |
| `compute_stats.py` | `evaluation/analysis/compute_stats.py` |
| `metrics_harness.py` | `evaluation/analysis/metrics_harness.py` |
| `citation_faithfulness.py` | `evaluation/analysis/citation_faithfulness.py` |
| `disagreement_taxonomy.py` | `evaluation/analysis/disagreement_taxonomy.py` |
| `run_p3_report.py` | `evaluation/analysis/run_p3_report.py` |
| `run_anchoring_diagnostic.py` | `evaluation/analysis/run_anchoring_diagnostic.py` |
| `adversarial_verifier.py` | `evaluation/analysis/adversarial_verifier.py` |
| `synthetic_typologies.py` | `evaluation/synthetic/synthetic_typologies.py` |
| `synthetic_overlay.py` | `evaluation/synthetic/synthetic_overlay.py` |
| `run_synthetic_benchmark.py` | `evaluation/synthetic/run_synthetic_benchmark.py` |
| `test_synthetic_overlay.py` | `evaluation/synthetic/test_synthetic_overlay.py` |
| `test_synthetic_typologies.py` | `evaluation/synthetic/test_synthetic_typologies.py` |

New files: `evaluation/__init__.py` (documented, no submodule imports),
`evaluation/{builders,analysis,synthetic}/__init__.py` (empty).

### Code changes required by the move

1. **`_ROOT` depth.** Seven harnesses computed `_ROOT = Path(__file__).resolve().parent`
   and used it both for `sys.path.insert(...)` (so `import agent1_detection` resolves)
   and as the subprocess `cwd`. In every case `_ROOT` means *repo root*, so all seven
   became `Path(__file__).resolve().parents[2]`. Verified at runtime: all four
   spot-checked modules resolve `_ROOT` to the repo root.
2. **Subprocess chain.** `metrics_harness` -> `run_p3_report` -> {`disagreement_taxonomy`,
   `citation_faithfulness`} invoked children by file path (`_ROOT / script`). Those are
   now invoked as modules (`python -m evaluation.analysis.<name>`), which keeps the repo
   root on the child's `sys.path`. `cwd` remains the repo root so the children's relative
   `data/` defaults still resolve. The full nested chain was executed and exits 0.
3. **Synthetic cross-imports.** `from synthetic_typologies import ...` /
   `from synthetic_overlay import ...` -> `from evaluation.synthetic.<mod> import ...`
   in 4 files.
4. **Usage strings + prose.** `python <name>.py` -> `python -m evaluation.<sub>.<name>`
   and bare `<name>.py` -> `evaluation/<sub>/<name>.py` across 16 `.py`/`.md` files
   (incl. `results.md`, `PROBLEM1_CHANGE_REPORT.md`).

### Data note
`data/stats_summary.json` shows a one-line diff: its self-referential
`_provenance.generated_by` field went from `compute_stats.py` to
`evaluation/analysis/compute_stats.py`. **Every statistic is byte-identical**
(verified by comparing the parsed JSON with `_provenance.generated_by` removed).

### Pre-existing issue found, NOT introduced by this move (left as-is)
`metrics_harness.py --recovery` still defaults to `data/recovery_results.json`
(the superseded pre-fix run, recovery 0/40), whereas the committed
`data/p3_metrics_final.json` was generated from `data/recovery_postfix.json`
(recovery 31/40). Running the harness with defaults therefore does *not*
reproduce the committed artifact; running it with
`--recovery data/recovery_postfix.json` reproduces it **exactly**. The same stale
default is present on `main` (verified via `git show main:metrics_harness.py`),
so this is a pre-existing reproducibility trap, not reorg breakage.

**Phase 2 verification: 46/46 tests passed. 18/18 package smoke-imports OK.
Nested subprocess chain executed end-to-end (exit 0). `metrics_harness` output
reproduces the committed artifact byte-identically when given the correct input.**

---

## Phase 3 — `docs/`

| Old path | New path |
|---|---|
| `CLAUDE.md` | `docs/CLAUDE.md` |
| `HARD_CASE_BENCHMARK_DESIGN.md` | `docs/HARD_CASE_BENCHMARK_DESIGN.md` |
| `PROBLEM1_CHANGE_REPORT.md` | `docs/PROBLEM1_CHANGE_REPORT.md` |
| `SETUP_GUIDE.md` | `docs/SETUP_GUIDE.md` |
| `pipeline_deep_dive.md` | `docs/pipeline_deep_dive.md` |
| `results.md` | `docs/results.md` |

`README.md` stays at the repo root, as specified. `REORG_LOG.md` (this file) also
stays at the root.

**Reference updates:** `README.md` (links now `docs/...`), `requirements.txt`,
`run_pipeline.py` (2 refs), `evaluation/builders/build_hard_case_set.py`,
`evaluation/synthetic/synthetic_typologies.py`. Inside `docs/`, sibling references
stay bare (same directory) and `README.md` references became `../README.md`.

`README.md`'s "Project structure" tree was rewritten to reflect the new layout
(docs/, evaluation/, results/, triage/, renamed agent packages).

> **ACTION REQUIRED — `docs/CLAUDE.md`.** Moving `CLAUDE.md` off the repo root was
> done as instructed, but Claude Code auto-loads project instructions from
> **`./CLAUDE.md` at the repo root**. At `docs/CLAUDE.md` it will no longer be
> picked up automatically when working from the root. If you want that behaviour
> back, either `git mv docs/CLAUDE.md CLAUDE.md`, or leave a root `CLAUDE.md`
> containing a single `@docs/CLAUDE.md` include line. Flagged, not decided.

**Phase 3 verification: 46/46 tests passed. Smoke imports OK.**

---

## Phase 4 — `results/` (paper evidence) split from `data/` (regenerable inputs)

| Old path | New path |
|---|---|
| `data/anchoring_calibration.json` | `results/anchoring_calibration.json` |
| `data/anchoring_results.json` | `results/anchoring_results.json` |
| `data/compliance_assessments.json` | `results/compliance_assessments.json` |
| `data/fp_licit_override.json` | `results/fp_licit_override.json` |
| `data/fp_postfix.json` | `results/fp_postfix.json` |
| `data/p3_metrics_final.json` | `results/p3_metrics_final.json` |
| `data/recovery_postfix.json` | `results/recovery_postfix.json` |
| `data/recovery_results.json` | `results/recovery_results.json` |
| `data/recovery_results_override.json` | `results/recovery_results_override.json` |
| `data/stats_summary.json` | `results/stats_summary.json` |
| `data/synthetic_results.json` | `results/synthetic_results.json` |
| `data/synthetic_smoke.json` | `results/synthetic_smoke.json` |
| `data/taxonomy_sample_assessments.json` | `results/taxonomy_sample_assessments.json` |
| `data/trace_140707.json` | `results/trace_140707.json` |
| `data/trace_16648.json` | `results/trace_16648.json` |
| `data/verifier_results.json` | `results/verifier_results.json` |
| `p3_report.json` (repo root) | `results/p3_report.json` |

### Deliberately LEFT in `data/`
`actor_data.pt`, `tx_data.pt`, `id_maps.pkl`, `cross_links.pkl`, `scalers.pkl`
(preprocessed tensors), `tx_scores.json`, `wallet_scores.json` (regenerable score
caches), and **`hard_cases.json`**.

> **Judgment call — `data/hard_cases.json`.** It is produced by
> `evaluation/builders/build_hard_case_set.py`, but it is an experiment *input*
> case set (deterministic, no LLM, regenerable) consumed by the recovery/verifier
> builders, not a result. It stayed in `data/`. Move it to `results/` if you'd
> rather treat the frozen case set as paper evidence.

### Reference updates
19 files updated. All `--out` / `--input` argparse defaults, `compute_stats.py`'s
three hardcoded `open()` paths, and `run_pipeline.py`'s two
`_ROOT / "data" / "compliance_assessments.json"` path-segment constructions now
point at `results/`. The `/ "data" /` constructions in `agent1_detection/*` were
left alone — they reference tensors and caches that correctly stay in `data/`.

Verified programmatically: every `data|results|index|model_outputs/*.json|pt|pkl`
path literal in the codebase resolves to a file that exists on disk.

### Data preservation (verified by blob SHA, not by file bytes)
Comparing `main:data/<f>` to the staged `results/<f>` **blob SHA**:
**15 of 17 are byte-identical.** The 2 that changed are the two artifacts I
deliberately regenerated so their self-recorded provenance points at the new
locations:
- `results/stats_summary.json` — `_provenance.inputs` `data/...` -> `results/...`
- `results/p3_metrics_final.json` — `sources.{assessments,recovery}` `data/...` -> `results/...`

For both, the parsed JSON with the provenance block removed is **identical** to the
`main` version, i.e. no statistic changed. (Note: a naive byte-compare of
`git show main:<f>` against the working file shows every file as "differing" —
that is `core.autocrlf` LF->CRLF on checkout, not a content change.)

### Re-run verification
- `python -m evaluation.analysis.compute_stats` -> exit 0, all statistics reproduce.
- `python -m evaluation.analysis.metrics_harness --recovery results/recovery_postfix.json`
  -> exit 0, full nested subprocess chain, output identical to the committed artifact.

**Phase 4 verification: 46/46 tests passed. All path literals resolve. Analysis
scripts re-run clean and reproduce the committed numbers.**

---

## Phase 5 — Housekeeping (no moves)

### DONE
1. **`requirements.txt` de-duplicated.** The file had two appended blocks with 10
   packages listed twice. Now one commented, grouped list. Package set preserved
   exactly, with **one deliberate exception**: the bare `torch` line is gone.
   The original file contradicted itself — it said *"Do NOT install torch from
   this file if you want CUDA support"* and then listed bare `torch` six lines
   later. Resolved in favour of the comment (torch stays commented out, as the
   instruction to keep the torch-manual comments implies).
   > **Consequence:** `pip install -r requirements.txt` no longer pulls torch.
   > Users must install it first per `docs/SETUP_GUIDE.md` Step 2 (which is what
   > the guide already told them to do). Re-add the bare `torch` line if you'd
   > rather the file be self-sufficient on CPU.
2. **`.gitattributes` stale rules removed.** Dropped the 5 explicit
   `Data/*.csv` rules. Verified first: 0 tracked `Data/` paths, and `Data` on
   disk is just Windows case-insensitivity resolving to `data/` (confirmed via
   `os.path.samefile`). The generic `*.csv` rule is retained and still covers
   those files if they are ever added. **LFS tracking verified unchanged: 26 files.**
3. **`.gitignore` extended** with `.vscode/`, `.idea/`, `*.egg-info/`,
   `.ipynb_checkpoints/`. Verified no currently-tracked file matches the new
   rules (nothing gets orphaned).
4. **`pyproject.toml` added** — declares `requires-python = ">=3.12"`, the 11
   runtime deps (parity with `requirements.txt` verified programmatically),
   `pytest` as a test extra, and the 7 packages. Torch deliberately excluded, for
   the same reason as above. Adding it changes pytest's rootdir anchor, so the
   suite was re-run immediately: still 46/46, still 46 collected.
5. **`p3_report.json` write path** — already fixed in Phase 4; the default is now
   `results/p3_report.json` and the file itself was moved there.

### NOT DONE — the 4 stray root dumps were NOT deleted
The instruction was to delete them *only after confirming `p3_report.json`
supersedes them*. **It does not.** Verified:

| File | Finding | Verdict |
|---|---|---|
| `eval_output.txt` | **NOT cruft.** Contains the WalletGAT per-seed + 5-seed ensemble test metrics. It is the backing evidence for **AUC 0.7040 / F1 0.2753**, which appears in `README.md:129` and `:139`, `agent1_detection/TOOLS.md:58` and `wallet_gnn/README.md:84` — and `wallet_gnn/README.md:86` cites it **by name**: *"(full numbers in `eval_output.txt` at the repo root.)"* | **KEEP** — deleting it destroys the source for a headline number and breaks a live doc citation |
| `taxonomy_out.json` | Generated from `compliance_assessments.json` at **n=3**. `p3_report.json` was generated from `taxonomy_sample_assessments.json` at **n=160**. Same schema, completely different run. The committed `compliance_assessments.json` now holds **n=1**, so this run is **no longer reproducible** from committed data. | **KEEP** — not superseded, not reproducible |
| `faithfulness_report.json` | Same n=3 run as above; records `input: compliance_assessments.json`. Every value differs from `p3_report.json`'s. | **KEEP** — not superseded, not reproducible |
| `retrieval_test_out.txt` | Genuine console noise (HF download progress bars, ANSI escape codes). Unreferenced by any file. **But `p3_report.json` does not supersede it either** — different tool entirely — so the stated precondition is still not met. | **KEPT pending your call.** This is the only one of the four I'd actually recommend deleting. |

**Phase 5 verification: 46/46 tests passed, 46 collected (pytest rootdir unaffected).**

---

## Phase 6 — Final verification

| Check | Result |
|---|---|
| Full test suite | **46 passed, 0 failed** (identical to the pre-reorg baseline) |
| Package smoke-imports | **86/87 OK** (1 pre-existing failure, see below; 1 skipped by design) |
| `git status` | **clean** |
| Deletions vs `main` | **0** |
| Tracked files | 151 -> 157 (+6: `REORG_LOG.md`, `pyproject.toml`, 4 `__init__.py`) |
| Renames recorded | **116** (`git log --follow` works throughout) |
| Git LFS | **26 files**, unchanged |
| `main` branch | untouched at `45328a3` |
| Stale-reference grep | no remaining refs to old module names or old paths |
| Doc path audit | 28 distinct `data/`+`results/` paths cited in docs; 21 resolve, 7 dangling — **all 7 pre-existing** (verified absent on `main` too) or intentionally not-yet-produced |

### Pre-existing issues found during verification — NOT introduced here, NOT fixed

1. **`agent1_detection/src/data/pipeline.py` cannot be imported as a module.**
   Line 15 is `from src.config import (...)` — a bare `src` import. So
   `python -m agent1_detection.src.data.pipeline`, which is the command
   **`docs/SETUP_GUIDE.md:67` tells users to run**, fails with
   `ModuleNotFoundError: No module named 'src'`. Verified identical on `main`
   (`python -m agent1.src.data.pipeline` fails the same way), so this predates the
   reorg. It only imports with `agent1_detection/` itself on `sys.path`.
   *One-line fix if you want it:* change line 15 to
   `from agent1_detection.src.config import (...)`. Left alone because it is a
   behaviour change outside the scope of a reorganization.
2. **`evaluation/analysis/compute_stats.py` has no `if __name__ == "__main__"` guard.**
   Importing the module runs the entire analysis and rewrites
   `results/stats_summary.json`. This is why `evaluation/__init__.py` imports no
   submodules. *Fix if you want it:* wrap the body in a `main()`.
3. **`metrics_harness.py --recovery` defaults to the superseded pre-fix file**
   (`results/recovery_results.json`, recovery 0/40) rather than
   `results/recovery_postfix.json` (31/40), so running it with defaults does not
   reproduce the committed `p3_metrics_final.json`. Present on `main`.
4. **`agent1_detection/requirements.txt` is fully subsumed** by the root
   `requirements.txt` (an unpinned subset). Redundant; left in place.
5. **Stale `agent2_compliance/` comments** in `agent1_detection/wrapper.py` and
   `run_pipeline.py` refer to an old *project root* name. Left as found.

---

## Summary

| Phase | Moves | Tests after |
|---|---|---|
| 1 — rename agent packages | 77 files (2 dir renames) | 46/46 |
| 2 — `evaluation/` package | 16 files | 46/46 |
| 3 — `docs/` | 6 files | 46/46 |
| 4 — `results/` split from `data/` | 17 files | 46/46 |
| 5 — housekeeping (no moves) | 0 | 46/46 |
| 6 — final verification | 0 | 46/46 |
| **Total** | **116 renames, 0 deletions** | **46/46 throughout** |

Every move used `git mv`. To reverse the whole reorganization:
`git checkout main`. To reverse one move, swap the two paths in its table row and
`git mv` them back.
