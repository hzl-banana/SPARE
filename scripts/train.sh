#!/usr/bin/env bash
# Launch one SPARE stage on this node:  scripts/train.sh configs/robotwin/s1.json
# Multi-node: start the same command on every node with WORLD_SIZE (nodes), RANK (this node), MASTER_ADDR, MASTER_PORT.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SPARE_ROOT="${SPARE_ROOT:-$ROOT}"
: "${SPARE_RUNS:?set SPARE_RUNS to the directory that holds the stage runs}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.95}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec python -m spare.train --config "$@"
