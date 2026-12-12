#!/bin/sh
# Runs the 4 R2 integrations sequentially on MPS; one log per run in qc_reports/.
cd "$(dirname "$0")"
for t in CSF PBMC; do for k in sample dataset; do
  echo "=== $t batch_key=$k start $(date +%H:%M)"
  uv run python integrate_r2.py --tissue $t --batch-key $k --accelerator mps > "qc_reports/integration_${t}_${k}.log" 2>&1
  echo "=== $t batch_key=$k exit $? end $(date +%H:%M)"
done; done
