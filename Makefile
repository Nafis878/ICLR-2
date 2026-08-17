# Silent Cues — Makefile.
#
# Targets required by the Phase 0 prompt: smoke, verify, lockbox-check, test,
# figures, report. Everything else supports those.
#
# PY is overridable for a venv:  make test PY=.venv/Scripts/python
PY ?= python
PYTHONPATH := src
export PYTHONPATH

SMOKE_CFG ?= configs/smoke.yaml
PILOT_CFG ?= configs/pilot.yaml

.PHONY: help
help:
	@echo "Silent Cues targets:"
	@echo "  make test           - pytest (labels, splits, positions, cue-present-only, balance)"
	@echo "  make test-fast      - pytest excluding tests that load a model"
	@echo "  make smoke          - end-to-end tiny-model run, 20 questions, CPU (CLAUDE.md rule 7)"
	@echo "  make verify         - recompute every manifest checksum and diff (CLAUDE.md 3)"
	@echo "  make lockbox-check  - fail if anything reads the test split (CLAUDE.md rule 2)"
	@echo "  make power          - recompute the power analysis into results/power.json"
	@echo "  make prereg         - re-render PREREGISTRATION.md from prereg.yaml + power.json"
	@echo "  make download       - S0 dataset acquisition (pinned, checksummed)"
	@echo "  make revisions      - print pinned vs HEAD revisions for datasets and models"
	@echo "  make figures        - regenerate all figures from results/*.json only"
	@echo "  make report         - regenerate REPORT.md from results/paper_numbers.json"
	@echo "  make check-report   - fail if REPORT.md has a numeral with no results/ key"
	@echo "  make preflight      - test + lockbox-check + verify, i.e. the pre-commit gate"

# --------------------------------------------------------------------------- #
# Gates
# --------------------------------------------------------------------------- #

.PHONY: test
test:
	$(PY) -m pytest -q

.PHONY: test-fast
test-fast:
	$(PY) -m pytest -q -m "not slow"

.PHONY: lockbox-check
lockbox-check:
	$(PY) scripts/lockbox_check.py

.PHONY: verify
verify:
	$(PY) scripts/verify.py

# The gate CLAUDE.md 12 describes. Run before every commit.
.PHONY: preflight
preflight: test lockbox-check verify
	@echo "preflight: OK"

# --------------------------------------------------------------------------- #
# Phase 0 paths
# --------------------------------------------------------------------------- #

.PHONY: power
power:
	$(PY) -m silentcues.stats --power --n-questions 1200 --cluster-size 4

.PHONY: prereg
prereg: power
	$(PY) scripts/render_prereg.py

.PHONY: download
download:
	$(PY) -m silentcues.download --datasets configs/datasets.yaml

.PHONY: revisions
revisions:
	$(PY) scripts/resolve_revisions.py
	@echo ""
	$(PY) scripts/resolve_model_revisions.py

# Writes results/diag_clustering.json: the threshold calibration and the
# single-linkage chaining before/after. Every clustering figure quoted in
# DECISIONS.md D-007 and PHASE0_REPORT.md 7.4 is read from that file.
.PHONY: diag
diag:
	$(PY) scripts/diag_clustering.py

# CLAUDE.md rule 7: smoke first, always. SILENTCUES_TINY_MODEL=1 selects
# SmolLM2-135M on CPU; the tiny-model swap happens in modeling.effective_model so
# this exercises the same code path as a T4 run.
.PHONY: smoke
smoke:
	SILENTCUES_TINY_MODEL=1 $(PY) -m silentcues.pipeline --config $(SMOKE_CFG) --smoke

.PHONY: smoke-clean
smoke-clean:
	$(PY) scripts/clean_derived.py
	$(MAKE) smoke

# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #

.PHONY: figures
figures:
	$(PY) -m silentcues.figures --all

.PHONY: report
report:
	$(PY) -m silentcues.figures --report

.PHONY: check-report
check-report:
	$(PY) scripts/check_report.py

.PHONY: notebooks
notebooks:
	$(PY) scripts/make_notebooks.py
