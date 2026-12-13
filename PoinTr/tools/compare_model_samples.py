"""Join full-test scores and compare each model's strongest relative wins."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.compare_checkpoint_progress import CATEGORY_NAMES
from tools.plot_score_distribution import EVAL_DIRS, PROJECT_ROOT
from tools.render_artifacts import _configure_3d_axis, compute_shared_axis_bounds


MODELS = ('PCN', 'FoldingNet', 'PoinTr')
METRICS = {'cd_l1_raw': ('cd_l1_x1000', 1000), 'cd_l2_raw': ('cd_l2_x1000', 1000),
           'fscore': ('fscore', 1), 'precision': ('precision', 1),
           'recall': ('recall', 1), 'emd_raw': ('emd_x1000', 1000)}
SELECTION_METRICS = {'CDL1': ('cd_l1_raw', False), 'CDL2': ('cd_l2_raw', False),
                     'FScore': ('fscore', True), 'Precision': ('precision', True),
                     'Recall': ('recall', True), 'EMD': ('emd_raw', False)}
OUTPUT_DIR = PROJECT_ROOT / 'experiments/model_comparison'


def write_csv(path, rows, fieldnames=None):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_key(row):
    return row['taxonomy_id'], row['model_id'], row['view_id']


def sample_name(row):
    return f"{row['taxonomy_id']}_{row['model_id']}__view_{row['view_id']}"


def collect_scores(top_k, metric_name, output_dir):
    raw_metric, higher_is_better = SELECTION_METRICS[metric_name]
    selection_label, _ = METRICS[raw_metric]
    sources = {}
    for model, folder in EVAL_DIRS.items():
        with (folder / 'sample_metrics.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        sources[model] = {sample_key(row): row for row in rows}
        if len(rows) != 1200 or len(sources[model]) != 1200:
            raise ValueError(f'{model}: expected 1200 distinct test samples')
        if set(sources[model]) != set(sources['PCN']):
            raise ValueError(f'{model}: sample identities differ from PCN')

    combined = []
    groups = {model: [] for model in MODELS}
    for key in sorted(sources['PCN']):
        row = dict(zip(('taxonomy_id', 'model_id', 'view_id'), key))
        row['category_name'] = CATEGORY_NAMES[key[0]]
        for model in MODELS:
            source = sources[model][key]
            for metric, (label, scale) in METRICS.items():
                row[f'{model.lower()}_{label}'] = float(source[metric]) * scale
            row[f'{model.lower()}_pointcloud_path'] = (
                EVAL_DIRS[model].parents[1] / source['pointcloud_path']
            ).relative_to(PROJECT_ROOT).as_posix()
        order = sorted(MODELS, key=lambda model: row[f'{model.lower()}_{selection_label}'],
                       reverse=higher_is_better)
        margin = (row[f'{order[0].lower()}_{selection_label}'] -
                  row[f'{order[1].lower()}_{selection_label}'])
        if not higher_is_better:
            margin = -margin
        row.update(selection_metric=metric_name, winner=order[0] if margin > 0 else 'tie',
                   selection_min_margin=margin, winner_rank='')
        combined.append(row)
        if margin > 0:
            groups[order[0]].append(row)

    selected = []
    for model, rows in groups.items():
        rows.sort(key=lambda row: (-row['selection_min_margin'], sample_key(row)))
        for rank, row in enumerate(rows, 1):
            row['winner_rank'] = rank
        write_csv(output_dir / f'{model.lower()}_wins.csv', rows, list(combined[0]))
        selected.extend({**row, 'comparison_image_path':
                         f"images/{metric_name}/{model.lower()}_{int(row['winner_rank']):02d}_{sample_name(row)}.png"}
                        for row in rows[:top_k])
        print(f'{metric_name} | {model}: {len(rows)} strict wins; selected {len(rows[:top_k])}', flush=True)
    write_csv(output_dir / 'all_sample_scores.csv', combined)
    write_csv(output_dir / 'selected_cases.csv', selected)

    summary = []
    for taxonomy in sorted({row['taxonomy_id'] for row in combined}):
        rows = [row for row in combined if row['taxonomy_id'] == taxonomy]
        item = dict(taxonomy_id=taxonomy, category_name=CATEGORY_NAMES[taxonomy], count=len(rows))
        for model in MODELS:
            item[f'{model.lower()}_wins'] = sum(row['winner'] == model for row in rows)
            for label, _ in METRICS.values():
                column = f'{model.lower()}_{label}'
                item[column] = float(np.mean([row[column] for row in rows]))
        item['ties'] = sum(row['winner'] == 'tie' for row in rows)
        summary.append(item)
    write_csv(output_dir / 'category_summary.csv', summary)
    return selected, sources


def load_shared_inputs(cases):
    sources = {}
    for case in cases:
        arrays = []
        for model in MODELS:
            path = PROJECT_ROOT / case[f'{model.lower()}_pointcloud_path']
            with np.load(path, allow_pickle=False) as sample:
                arrays.append({key: sample[key] for key in
                               ('input', 'gt', 'input_sample_indices', 'input_valid_mask')})
        for key in arrays[0]:
            if not all(np.array_equal(arrays[0][key], sample[key]) for sample in arrays[1:]):
                raise ValueError(f'{sample_name(case)}: models have different cached {key}')
        sources[sample_key(case)] = arrays[0]
    return sources


def run_inference(cases, scores, metric_name, output_dir):
    import torch
    from easydict import EasyDict
    from tools import builder
    from utils.metrics import compute_sample_metrics

    torch.manual_seed(0)
    np.random.seed(0)
    raw_metric, higher_is_better = SELECTION_METRICS[metric_name]
    label, scale = METRICS[raw_metric]
    shared_inputs = load_shared_inputs(cases)
    rows = []
    provenance = {'selection_metric': metric_name, 'seed': 0, 'torch_version': torch.__version__,
                  'emd_eps': 0.005, 'emd_iterations': 100,
                  'device': torch.cuda.get_device_name(0), 'models': {}}
    for model_name in MODELS:
        artifacts = EVAL_DIRS[model_name].parents[1]
        config = json.loads((artifacts / 'model_config.json').read_text(encoding='utf-8'))
        score_row = next(iter(scores[model_name].values()))
        checkpoint = artifacts / score_row['checkpoint_path']
        metadata = torch.load(checkpoint, map_location='cpu', weights_only=False)
        epoch = int(metadata['epoch'])
        if epoch != int(score_row['epoch']):
            raise ValueError(f'{model_name}: checkpoint epoch differs from archived test')
        del metadata
        model = builder.model_builder(EasyDict(config['model'])).cuda().eval()
        builder.load_model(model, str(checkpoint))
        provenance['models'][model_name] = {
            'epoch': epoch, 'model': config['model'],
            'checkpoint_path': checkpoint.relative_to(PROJECT_ROOT).as_posix(),
            'score_csv': (EVAL_DIRS[model_name] / 'sample_metrics.csv').relative_to(PROJECT_ROOT).as_posix(),
        }
        with torch.inference_mode():
            for case in cases:
                source = shared_inputs[sample_key(case)]
                partial = torch.from_numpy(source['input']).float().unsqueeze(0).cuda()
                gt = torch.from_numpy(source['gt']).float().unsqueeze(0).cuda()
                result = model(partial)
                prediction = result[-1][0].cpu().numpy()
                if prediction.shape != (16384, 3) or not np.isfinite(prediction).all():
                    raise ValueError(f'{model_name}: invalid prediction for {sample_name(case)}')
                metrics = compute_sample_metrics(result[-1], gt, require_emd=True)
                if not all(np.isfinite(value) for value in metrics.values()):
                    raise ValueError(f'{model_name}: non-finite metrics for {sample_name(case)}')
                path = Path('predictions') / metric_name / model_name / f'{sample_name(case)}.npz'
                (OUTPUT_DIR / path).parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(OUTPUT_DIR / path, **source, prediction=prediction,
                                    first_output=result[0][0].cpu().numpy())
                archived = case[f'{model_name.lower()}_{label}']
                rows.append({**{key: case[key] for key in
                                ('taxonomy_id', 'model_id', 'view_id', 'winner', 'winner_rank')},
                             'selection_metric': metric_name, 'model': model_name,
                             'checkpoint_epoch': epoch, **metrics,
                             'archived_selection_score': archived,
                             'selection_score_delta': metrics[raw_metric] * scale - archived,
                             'prediction_path': path.as_posix()})
                print(f"{metric_name} | {model_name} | {sample_name(case)} | "
                      f"{metrics[raw_metric] * scale:.4f} (archived {archived:.4f})", flush=True)
        write_csv(output_dir / 'inference_metrics.csv', rows)
        del model, result, partial, gt
        torch.cuda.empty_cache()
    for case in cases:
        case_rows = [row for row in rows if sample_key(row) == sample_key(case)]
        ordered = sorted(case_rows, key=lambda row: row[raw_metric], reverse=higher_is_better)
        winner = ordered[0]['model'] if ordered[0][raw_metric] != ordered[1][raw_metric] else 'tie'
        for row in case_rows:
            row.update(rerun_winner=winner, winner_preserved=int(winner == case['winner']))
    write_csv(output_dir / 'inference_metrics.csv', rows)
    (output_dir / 'inference_run.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    return rows


def render_comparisons(cases, metrics, metric_name):
    raw_metric, higher_is_better = SELECTION_METRICS[metric_name]
    _, scale = METRICS[raw_metric]
    image_dir = OUTPUT_DIR / 'images' / metric_name
    image_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        panels = []
        for model_name in MODELS:
            row = next(row for row in metrics if row['model'] == model_name
                       and sample_key(row) == sample_key(case))
            with np.load(OUTPUT_DIR / row['prediction_path'], allow_pickle=False) as sample:
                title = (f"{model_name} | {metric_name}: {row[raw_metric] * scale:.4f}\n"
                         f"CDL1 {row['cd_l1_raw'] * 1000:.3f} | CDL2 {row['cd_l2_raw'] * 1000:.3f}"
                         f" | EMD {row['emd_raw'] * 1000:.3f}\n"
                         f"F {row['fscore']:.3f} | P {row['precision']:.3f} | R {row['recall']:.3f}")
                panels.append((title, sample['prediction']))
                valid_input = sample['input'][sample['input_valid_mask'].astype(bool)]
                gt = sample['gt']
        lo, hi = compute_shared_axis_bounds(valid_input, np.concatenate([p[1] for p in panels]), gt)
        panels = [('Input', valid_input)] + panels + [('GT', gt)]
        fig = plt.figure(figsize=(16, 4.4), dpi=160, facecolor='white')
        for index, (title, points) in enumerate(panels, 1):
            ax = fig.add_subplot(1, 5, index, projection='3d')
            _configure_3d_axis(ax, lo, hi)
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=0.4, c='#1f77b4',
                       alpha=0.8, linewidths=0, depthshade=False)
            ax.set_title(title, fontsize=8)
        direction = 'maximum' if higher_is_better else 'minimum'
        rerun_winner = next(row['rerun_winner'] for row in metrics if sample_key(row) == sample_key(case))
        fig.suptitle(f"Historical {metric_name} {direction}: {case['winner']} #{case['winner_rank']} | "
                     f"{case['category_name']} / {case['model_id']} | view {case['view_id']}", fontsize=10)
        fig.text(0.5, 0.015, f'Rerun {metric_name} best: {rerun_winner} | Distances x1000; F/P/R at 0.01',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 0.89))
        fig.savefig(OUTPUT_DIR / case['comparison_image_path'], bbox_inches='tight', pad_inches=0.15)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--infer', action='store_true', help='Run all three checkpoints on the selected cases')
    parser.add_argument('--top-k', type=int, default=5, help='Cases per winner group (default: 5)')
    parser.add_argument('--metrics', nargs='+', choices=SELECTION_METRICS, default=['CDL1'],
                        help='Selection metrics (default: CDL1)')
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    OUTPUT_DIR.mkdir(exist_ok=True)
    for metric_name in args.metrics:
        output_dir = OUTPUT_DIR if metric_name == 'CDL1' else OUTPUT_DIR / 'selections' / metric_name
        output_dir.mkdir(parents=True, exist_ok=True)
        cases, scores = collect_scores(args.top_k, metric_name, output_dir)
        if args.infer:
            metrics = run_inference(cases, scores, metric_name, output_dir)
            render_comparisons(cases, metrics, metric_name)
    print(f'Results: {OUTPUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
