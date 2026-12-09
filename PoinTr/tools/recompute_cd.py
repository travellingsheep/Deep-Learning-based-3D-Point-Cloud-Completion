"""Recompute only CD-L1/CD-L2 from saved predictions, without model inference.

Run from the project root, for example::

    python PoinTr/tools/recompute_cd.py --artifacts_dir <artifacts> --split test --epoch 298

Sample and summary CSVs are updated in place. Other metrics and NPZ files
are preserved. Run render_artifacts.py afterwards to replace the old cases
and image references. Epoch-local conventions describe the corrected CD;
the root conventions remain the record for historical epochs.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render_artifacts import (
    _resolve_sample_npz_path, compute_chamfer_metrics, read_sample_metrics,
)
from utils import eval_artifacts


def recompute_cd(artifacts_dir, split, epoch):
    root = Path(artifacts_dir).resolve()
    eval_dir = root / split / f'epoch_{epoch:03d}'
    sample_path = eval_dir / 'sample_metrics.csv'
    summary_path = eval_dir / 'metric_summary.csv'
    fields, rows = read_sample_metrics(sample_path)
    if not rows:
        raise ValueError('No sample metrics to recompute.')
    with summary_path.open('r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        summary_fields = reader.fieldnames
        summaries = list(reader)

    run_id = rows[0]['run_id']
    for row in rows:
        if (row['run_id'], row['split'], int(row['epoch'])) != (run_id, split, epoch):
            raise ValueError('Sample CSV contains a different run, split or epoch.')
    paths = [_resolve_sample_npz_path(root, eval_dir, row) for row in rows]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    for index, (row, path) in enumerate(zip(rows, paths), 1):
        with np.load(path, allow_pickle=False) as arrays:
            metrics = compute_chamfer_metrics(arrays['prediction'], arrays['gt'])
        for field, value in metrics.items():
            row[field] = repr(value)
        if index % 100 == 0 or index == len(rows):
            print(f'[recompute_cd] {index}/{len(rows)}', flush=True)

    numeric_rows = []
    for row in rows:
        numeric = dict(row)
        for field in eval_artifacts.SAMPLE_METRIC_VALUES:
            numeric[field] = float(row[field]) if row[field] else None
        numeric_rows.append(numeric)
    recalculated = {
        (row['aggregation'], row['taxonomy_id']): row
        for row in eval_artifacts.summarize_epoch(numeric_rows, run_id, split, epoch)
    }
    if {(row['aggregation'], row['taxonomy_id']) for row in summaries} != set(recalculated):
        raise ValueError('Summary aggregations do not match the sample CSV.')
    for row in summaries:
        updated = recalculated[(row['aggregation'], row['taxonomy_id'])]
        if int(row['sample_count']) != updated['sample_count']:
            raise ValueError('Summary sample count does not match the sample CSV.')
        for field in ('cd_l1_raw', 'cd_l2_raw'):
            row[field] = repr(updated[field])

    eval_artifacts.write_csv(str(sample_path), fields, rows)
    eval_artifacts.write_csv(str(summary_path), summary_fields, summaries)
    eval_artifacts.write_epoch_metric_conventions(str(root), split, epoch)
    overall = recalculated[('sample_mean', '')]
    print(f"[recompute_cd] CD-L1 x1000={overall['cd_l1_raw'] * 1000:.6f}, "
          f"CD-L2 x1000={overall['cd_l2_raw'] * 1000:.6f}")
    print('[recompute_cd] Other metric cells and all NPZ files unchanged. '
          'Run render_artifacts.py next; existing cases/images still use the old ranking.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts_dir', required=True, type=Path)
    parser.add_argument('--split', required=True, choices=['val', 'test'])
    parser.add_argument('--epoch', required=True, type=int)
    args = parser.parse_args()
    recompute_cd(args.artifacts_dir, args.split, args.epoch)


if __name__ == '__main__':
    main()
