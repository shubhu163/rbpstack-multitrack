#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
: "${RBPTRACK_CHECKPOINT:?Set RBPTRACK_CHECKPOINT to a trusted multitrack checkpoint}"
: "${RBPTRACK_TRUST_CHECKPOINT:?Set RBPTRACK_TRUST_CHECKPOINT=1 only for a checkpoint you trust}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python train.py --config-name "${RBPTRACK_CONFIG:-k562}" run.test_only=true "$@"
