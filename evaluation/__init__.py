"""Offline evaluation harnesses (P3).

Subpackages are intentionally NOT imported here: `evaluation.analysis.compute_stats`
executes its full analysis at module import time (it has no `if __name__` guard),
so importing it as a side effect of `import evaluation` would rewrite
`results/stats_summary.json`. Import the specific module you need, or run it with
`python -m evaluation.<sub>.<module>`.
"""
