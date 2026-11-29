#!/usr/bin/env bash
set -eu
: "${CONDA_PREFIX:?Run inside the llm-scratch environment}"
test "${CONDA_PREFIX##*/}" = llm-scratch
install -D -m 644 scripts/conda/activate.sh "$CONDA_PREFIX/etc/conda/activate.d/llm-scratch.sh"
install -D -m 644 scripts/conda/deactivate.sh "$CONDA_PREFIX/etc/conda/deactivate.d/llm-scratch.sh"
