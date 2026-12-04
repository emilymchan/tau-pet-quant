#!/bin/bash
# Run the test suite as a short batch job (nothing runs on the login node):
#   ~/script_templates/slurm_direct_run.sh scripts/slurm/test.json scripts/run_tests.sh \
#       --conda-env tau-quant --log /lustre/groups/iml/projects/emily/tau-pet-quant/derived/jobs
cd "$(dirname "$0")/.." && python -m pytest -q
status=$?
rmdir "$1" 2>/dev/null  # the template's results folder, if empty (rmdir never removes files)
exit $status
