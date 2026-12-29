#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source venv/bin/activate
export PYTHONUNBUFFERED=1
unset RIDE_MODEL_SEED
backup=data/before_purge
mkdir "$backup"
cp -a --reflink=auto data/{prepared,models,predictions} reports "$backup/"
exec > reports/purged.log 2>&1
PYTHONPATH=src python -m unittest discover -s tests -v
python src/prepare_data.py
python src/run_validation.py
python src/validate_intervals.py --block week
repo="$PWD"
mkdir -p reports/purge_comparison
for seed in 42 43 44; do
    (cd reports/purge_comparison && python "$repo/src/compare_purge.py" "$repo" "$seed")
done
echo "Purged run complete"
