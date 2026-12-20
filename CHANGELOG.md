# Changelog

## Unreleased

- Rewrote README: design rationale, architecture diagram, verified results
  and coefficients, CLI reference, Python API, sample output, limitations
  and ethics section, roadmap. Removed stale references to files that are
  not in the repository.
- Added `examples/api_usage.py`: runnable programmatic API example,
  including the strict-validation error demo.
- Expanded `.gitignore` for virtualenvs and generated artifacts
  (`*.pkl`, `metrics.json`).

## 1.0.0

- Initial release: deterministic synthetic data generator, logistic
  regression pipeline (`StandardScaler` → `LogisticRegression` with
  `class_weight="balanced"`), strict input validation, per-student factor
  explanations, rule-based support suggestions, CLI
  (`demo` / `train` / `predict` / `predict-csv`), and 15 unit tests.
