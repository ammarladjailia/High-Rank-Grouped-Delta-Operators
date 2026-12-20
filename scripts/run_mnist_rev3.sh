#!/usr/bin/env bash
# Revision 3: MNIST runs for the 9 models of Table 5 (5 seeds, 20 epochs), then aggregation.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
LOG=logs/mnist_rev3.log
mkdir -p logs
echo "=== [$(date)] START MNIST REVISION 3 ===" | tee -a $LOG
# fast models first, delta models after
for n in vanilla senet canet residual_adapter_parameter_matched ddl rank_1 beta_01 beta_02 beta_03; do
  echo "=== [$(date)] mnist_$n ===" | tee -a $LOG
  $PYTHON train_mnist.py --config configs/mnist_$n.yaml 2>&1 | grep -v Warning | tee -a $LOG
done
$PYTHON scripts/aggregate_mnist.py 2>&1 | tee -a $LOG
echo "=== [$(date)] ALL MNIST REVISION 3 RUNS AND AGGREGATION COMPLETE ===" | tee -a $LOG
