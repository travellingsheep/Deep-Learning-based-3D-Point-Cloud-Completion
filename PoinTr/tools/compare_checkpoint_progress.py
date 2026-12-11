"""Track fixed best/worst test cases through saved training checkpoints."""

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
from tools.render_artifacts import _configure_3d_axis, compute_shared_axis_bounds


CATEGORY_NAMES = {
    item['taxonomy_id']: item['taxonomy_name']
    for item in json.loads((Path(__file__).resolve().parents[1] / 'data/PCN/PCN.json').read_text(encoding='utf-8'))
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--best-epoch', type=int, required=True)
    parser.add_argument('--epochs', type=int, nargs='+', required=True,
                        help='Saved checkpoint epochs to compare, including best')
    parser.add_argument('--case', action='append', required=True,
                        help='case_type:rank:taxonomy_id:model_id:view_id (from cases.csv)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--render-only', action='store_true',
                        help='Redraw from the saved predictions and metrics without inference')
    return parser.parse_args()


def read_cases(args):
    cases = []
    for value in args.case:
        case_type, rank, taxonomy_id, model_id, view_id = value.split(':')
        cases.append(dict(case_type=case_type, case_rank=int(rank), taxonomy_id=taxonomy_id,
                          model_id=model_id, view_id=view_id))
    keys = [(c['taxonomy_id'], c['model_id'], c['view_id']) for c in cases]
    if len(cases) != 10 or len(set(keys)) != 10:
        raise ValueError('Expected ten distinct cases: five success and five failure cases')
    for group in ('success', 'failure'):
        if sorted(c['case_rank'] for c in cases if c['case_type'] == group) != list(range(1, 6)):
            raise ValueError(f'Expected {group} ranks 1 through 5')
    return cases


def case_name(case):
    return (f"{case['case_type']}_{int(case['case_rank']):02d}_{case['taxonomy_id']}_"
            f"{case['model_id']}__view_{case['view_id']}")


def source_path(eval_dir, case):
    return (eval_dir / 'samples' / case['taxonomy_id'] /
            f"{case['model_id']}__view_{case['view_id']}" / 'sample.npz')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_inference(args, cases, eval_dir, output_dir):
    import torch
    from easydict import EasyDict
    from tools import builder
    from utils.metrics import compute_sample_metrics

    with (args.artifacts_dir / 'model_config.json').open(encoding='utf-8') as stream:
        model_config = json.load(stream)['model']
    model = builder.model_builder(EasyDict(model_config)).to(args.device)
    model.eval()

    checkpoints = {}
    for epoch in args.epochs:
        filename = 'ckpt-best.pth' if epoch == args.best_epoch else f'ckpt-epoch-{epoch:03d}.pth'
        path = args.checkpoint_dir / filename
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if int(checkpoint['epoch']) != epoch:
            raise ValueError(f'Checkpoint {path} does not contain epoch {epoch}')
        checkpoints[epoch] = path
        del checkpoint

    sources = {}
    for case in cases:
        with np.load(source_path(eval_dir, case), allow_pickle=False) as sample:
            sources[case_name(case)] = {key: sample[key] for key in
                                       ('input', 'gt', 'input_sample_indices', 'input_valid_mask')}

    rows = []
    with torch.inference_mode():
        for epoch, checkpoint_path in sorted(checkpoints.items()):
            builder.load_model(model, str(checkpoint_path))
            for case in cases:
                name = case_name(case)
                source = sources[name]
                partial = torch.from_numpy(source['input']).float().unsqueeze(0).to(args.device)
                gt = torch.from_numpy(source['gt']).float().unsqueeze(0).to(args.device)
                ret = model(partial)
                metrics = compute_sample_metrics(ret[-1], gt)
                prediction_path = Path('predictions') / f'epoch_{epoch:03d}' / f'{name}.npz'
                (output_dir / prediction_path).parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(output_dir / prediction_path, **source,
                                    coarse=ret[0][0].cpu().numpy(), prediction=ret[-1][0].cpu().numpy())
                rows.append({**case, 'epoch': epoch, 'is_best': int(epoch == args.best_epoch),
                             'checkpoint_path': str(checkpoint_path.resolve()), **metrics,
                             'prediction_path': prediction_path.as_posix()})
                print(f"[{model_config['NAME']}] epoch {epoch}: {name} "
                      f"CD-L1={metrics['cd_l1_raw'] * 1000:.4f} F-score={metrics['fscore']:.4f}", flush=True)
            write_csv(output_dir / 'sample_metrics.csv', rows)
    write_csv(output_dir / 'selected_cases.csv', cases)
    conventions = eval_dir / 'metric_conventions.json'
    (output_dir / 'metric_conventions.json').write_text(conventions.read_text(encoding='utf-8'), encoding='utf-8')
    return rows


def render_case(case, rows, output_dir, best_epoch):
    name = case_name(case)
    selected = sorted((row for row in rows if case_name(row) == name), key=lambda row: int(row['epoch']))
    predictions = []
    for row in selected:
        with np.load(output_dir / row['prediction_path'], allow_pickle=False) as sample:
            predictions.append(sample['prediction'])
            valid_input = sample['input'][sample['input_valid_mask'].astype(bool)]
            gt = sample['gt']
    lo, hi = compute_shared_axis_bounds(valid_input, np.concatenate(predictions), gt)
    panels = [('Input', valid_input)]
    for row, prediction in zip(selected, predictions):
        epoch = int(row['epoch'])
        label = f'Epoch {epoch}' + (' (best)' if epoch == best_epoch else '')
        panels.append((f"{label}\nCD-L1 x1000: {float(row['cd_l1_raw']) * 1000:.4f}"
                       f" | F: {float(row['fscore']):.4f}", prediction))
    panels.append(('GT', gt))
    fig = plt.figure(figsize=(3.2 * len(panels), 3.7), dpi=160, facecolor='white')
    for index, (title, points) in enumerate(panels, 1):
        ax = fig.add_subplot(1, len(panels), index, projection='3d')
        _configure_3d_axis(ax, lo, hi)
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=0.4, c='#1f77b4',
                   alpha=0.8, linewidths=0, depthshade=False)
        ax.set_title(title, fontsize=9)
    fig.suptitle(f"{case['case_type']} | {CATEGORY_NAMES[case['taxonomy_id']]} / "
                 f"{case['model_id']} | view {case['view_id']}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(output_dir / 'images' / f'{name}_progress.png', bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)


def render_metric_curves(cases, rows, output_dir, best_epoch):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=160)
    for column, group in enumerate(('success', 'failure')):
        for index, (metric, scale, label) in enumerate((('cd_l1_raw', 1000, 'CD-L1 x1000 (lower is better)'),
                                                       ('fscore', 1, 'F-score@0.01 (higher is better)'))):
            ax = axes[index, column]
            for case in cases:
                if case['case_type'] != group:
                    continue
                selected = sorted((r for r in rows if case_name(r) == case_name(case)),
                                  key=lambda row: int(row['epoch']))
                ax.plot([int(r['epoch']) for r in selected], [float(r[metric]) * scale for r in selected],
                        marker='o', markersize=4,
                        label=f"{CATEGORY_NAMES[case['taxonomy_id']]} ({case['model_id'][:8]})")
            ax.axvline(best_epoch, color='gray', linestyle='--', label=f'Best epoch {best_epoch}')
            ax.set_xticks(sorted({int(row['epoch']) for row in rows}))
            ax.set(title=f'{"Best" if group == "success" else "Worst"} five cases selected at best checkpoint',
                   xlabel='Epoch', ylabel=label)
            if metric == 'fscore':
                ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / 'images' / 'metric_progress.png')
    plt.close(fig)


def main():
    args = parse_args()
    cases = read_cases(args)
    eval_dir = args.artifacts_dir / 'test' / f'epoch_{args.best_epoch:03d}'
    output_dir = eval_dir / 'checkpoint_progress'
    if args.render_only:
        with (output_dir / 'sample_metrics.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        rows = run_inference(args, cases, eval_dir, output_dir)
    rows = [row for row in rows if int(row['epoch']) in args.epochs]
    (output_dir / 'images').mkdir(exist_ok=True)
    for case in cases:
        render_case(case, rows, output_dir, args.best_epoch)
    render_metric_curves(cases, rows, output_dir, args.best_epoch)
    print(f'Rendered {len(rows)} sample/epoch results and 11 images to {output_dir.resolve()}', flush=True)


if __name__ == '__main__':
    main()
