"""Merge seven archived test CSVs, then select each experiment's own top five."""

import csv
import math
from pathlib import Path

from compare_model_samples import EVAL_DIRS, SELECTION_METRICS


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / 'results/model_comparison/best_cases'
IDENTITY = ('taxonomy_id', 'model_id', 'view_id')


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    merged = []
    reference_keys = None
    source_fields = None
    for experiment, folder in EVAL_DIRS.items():
        source = folder / 'sample_metrics.csv'
        with source.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        if source_fields is None:
            source_fields = fields
        if fields != source_fields:
            raise ValueError(f'{experiment}: test CSV columns differ')
        keys = {tuple(row[field] for field in IDENTITY) for row in rows}
        if len(rows) != 1200 or len(keys) != 1200:
            raise ValueError(f'{experiment}: expected 1200 distinct samples')
        if reference_keys is None:
            reference_keys = keys
        if keys != reference_keys:
            raise ValueError(f'{experiment}: test sample identities differ')
        for row in rows:
            if row['split'] != 'test' or not all(
                math.isfinite(float(row[field])) for field, _ in SELECTION_METRICS.values()
            ):
                raise ValueError(f'{experiment}: invalid test metrics')
            merged.append({'experiment': experiment,
                           'source_csv': source.relative_to(ROOT).as_posix(), **row})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    merged_fields = ['experiment', 'source_csv', *source_fields]
    merged_path = OUTPUT_DIR / 'merged_test_metrics.csv'
    write_csv(merged_path, merged, merged_fields)

    # Select from the merged CSV saved above, rather than from winner lists.
    with merged_path.open(encoding='utf-8-sig', newline='') as stream:
        merged = list(csv.DictReader(stream))
    selected = []
    selected_fields = ['selection_metric', 'selection_direction', 'selection_rank', *merged_fields]
    for metric, (field, higher_is_better) in SELECTION_METRICS.items():
        metric_rows = []
        for experiment in EVAL_DIRS:
            rows = [row for row in merged if row['experiment'] == experiment]
            rows.sort(key=lambda row: (
                -float(row[field]) if higher_is_better else float(row[field]),
                *(row[key] for key in IDENTITY),
            ))
            metric_rows.extend({
                'selection_metric': metric,
                'selection_direction': 'desc' if higher_is_better else 'asc',
                'selection_rank': rank,
                **row,
            } for rank, row in enumerate(rows[:5], 1))
        write_csv(OUTPUT_DIR / f'best5_{metric}.csv', metric_rows, selected_fields)
        selected.extend(metric_rows)
        print(f'{metric}: 7 experiments x 5 cases = {len(metric_rows)} records')
    write_csv(OUTPUT_DIR / 'best5_all_metrics.csv', selected, selected_fields)
    print(f'Merged: {len(merged)} rows; selected: {len(selected)} rows; output: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
