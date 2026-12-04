#!/bin/bash
# Run once in every copy of this repository. Enables the pre-commit check for real participant
# IDs and stores notebooks in git without outputs (they keep their outputs on disk).
cd "$(dirname "$0")/.." || exit 1
python=${PYTHON:-$(command -v python3)}
git config core.hooksPath .githooks
git config filter.strip-notebook-outputs.clean "$python $(pwd)/scripts/strip_notebook_outputs.py"
git config filter.strip-notebook-outputs.smudge cat
git config filter.strip-notebook-outputs.required true
echo "Safety checks enabled (pre-commit hook; notebook outputs stripped with $python)."
