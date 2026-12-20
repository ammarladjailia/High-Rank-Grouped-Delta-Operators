#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs outputs_archive

PYTHON="${PYTHON:-python}"
export PYTHONUNBUFFERED=1

echo "=== [$(date)] Starting Revision 3 CIFAR-10 training queue ==="

# Archive stale dry-run/incomplete DDL seed_2026 if no result.json
if [ -d "outputs/cifar10_ddl/seed_2026" ] && [ ! -f "outputs/cifar10_ddl/seed_2026/result.json" ]; then
    echo "Archiving incomplete outputs/cifar10_ddl/seed_2026..."
    mv outputs/cifar10_ddl/seed_2026 "outputs_archive/cifar10_ddl_incomplete_seed2026_$(date +%Y%m%d_%H%M%S)"
fi

echo "=== [$(date)] 1/3 Training DDL (G=1, r=1) across 5 seeds ==="
$PYTHON train.py --config configs/cifar10_ddl.yaml

echo "=== [$(date)] 2/3 Training HRG-Delta (G=1, r=16) across 5 seeds ==="
$PYTHON train.py --config configs/cifar10_g1_r16.yaml

echo "=== [$(date)] 3/3 Training HRG-Delta (G=8, r=2) across 5 seeds ==="
$PYTHON train.py --config configs/cifar10_g8_r2.yaml

echo "=== [$(date)] Running unified post-evaluation & canonical truth build ==="
$PYTHON scripts/build_canonical_truth.py --run-missing-post-eval
$PYTHON scripts/compare_groups_fixed_rank.py

echo "=== [$(date)] ALL REVISION 3 TRAININGS AND AGGREGATION COMPLETE ==="
