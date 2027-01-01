.PHONY: check results

check:
	uv run ruff check .
	uv run --extra transformer mypy
	uv run --extra transformer pytest

results:
	uv run python -m leakage_audit.experiment
	uv run python -m leakage_audit.calibration
	uv run python -m leakage_audit.figures
	uv run python -m agent_eval.harness
