"""Plot full-test best-checkpoint score frequencies for PCN, FoldingNet and PoinTr."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIRS = {
    'PCN': PROJECT_ROOT / 'experiments/PCN/visualization/test_pcn_vis/artifacts/test/epoch_150',
    'FoldingNet': PROJECT_ROOT / 'experiments/FoldingNet/PCN_models/test_foldingnet_best_vis/artifacts/test/epoch_146',
    'PoinTr': PROJECT_ROOT / 'experiments/PoinTr/PCN_models/test_pointr_best_vis/artifacts/test/epoch_298',
}
METRICS = (
    ('cd_l1_raw', 1000, 'CD-L1 x1000 (lower is better)'),
    ('fscore', 1, 'F-score@0.01 (higher is better)'),
)
COLORS = {'PCN': '#1f77b4', 'FoldingNet': '#ff7f0e', 'PoinTr': '#2ca02c'}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_scores():
    scores = {}
    sample_keys = None
    for model, folder in EVAL_DIRS.items():
        with (folder / 'sample_metrics.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        keys = {(row['taxonomy_id'], row['model_id'], row['view_id']) for row in rows}
        if len(rows) != 1200 or len(keys) != 1200:
            raise ValueError(f'{model}: expected 1200 distinct test samples')
        if sample_keys is not None and keys != sample_keys:
            raise ValueError('The models must be evaluated on the same test samples')
        sample_keys = keys
        scores[model] = {metric: np.array([float(row[metric]) * scale for row in rows])
                         for metric, scale, _ in METRICS}
    return scores


def draw_histogram(ax, values, edges, model, label):
    counts, _, _ = ax.hist(values, bins=edges, color=COLORS[model], edgecolor='white', linewidth=0.5)
    if int(counts.sum()) != len(values):
        raise ValueError(f'{model}: histogram bins do not cover all samples')
    ax.axvline(values.mean(), color='black', linestyle='--', label=f'Mean: {values.mean():.4f}')
    ax.axvline(np.median(values), color='crimson', linestyle=':', label=f'Median: {np.median(values):.4f}')
    ax.set(title=f'{model} | N = {len(values)}', xlabel=label, ylabel='Frequency (number of samples)')
    ax.set_xlim(edges[0], edges[-1])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9)


def main():
    scores = load_scores()
    output_dir = EVAL_DIRS['PCN'] / 'score_distribution'
    output_dir.mkdir(exist_ok=True)
    max_cd = max(values['cd_l1_raw'].max() for values in scores.values())
    bins = {'cd_l1_raw': np.arange(0, np.ceil(max_cd) + 1, 1), 'fscore': np.linspace(0, 1, 21)}

    # All models use identical bins and axis limits; frequencies are counts, not densities.
    fig, axes = plt.subplots(2, 3, figsize=(20, 9), dpi=160, sharex='row', sharey='row')
    for row, (metric, _, label) in enumerate(METRICS):
        for column, model in enumerate(scores):
            draw_histogram(axes[row, column], scores[model][metric], bins[metric], model, label)
    fig.suptitle('Best-checkpoint test score distributions | PCN epoch 150, FoldingNet epoch 146, PoinTr epoch 298')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_dir / 'pcn_foldingnet_pointr_score_distribution.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=160)
    for ax, (metric, _, label) in zip(axes, METRICS):
        draw_histogram(ax, scores['PCN'][metric], bins[metric], 'PCN', label)
    fig.suptitle('PCN best checkpoint (epoch 150) | Full test set')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_dir / 'pcn_score_distribution.png')
    plt.close(fig)

    summary = []
    frequencies = []
    for metric, _, label in METRICS:
        edges = bins[metric]
        counts = {model: np.histogram(values[metric], edges)[0] for model, values in scores.items()}
        for index in range(len(edges) - 1):
            frequencies.append({'metric': label, 'bin_left': edges[index], 'bin_right': edges[index + 1],
                                'interval': '[left, right]' if index == len(edges) - 2 else '[left, right)',
                                **{model: int(count[index]) for model, count in counts.items()}})
        for model, values in scores.items():
            values = values[metric]
            summary.append({'model': model, 'metric': label, 'count': len(values),
                            'mean': values.mean(), 'median': np.median(values), 'min': values.min(),
                            'p10': np.quantile(values, 0.1), 'p90': np.quantile(values, 0.9),
                            'p95': np.quantile(values, 0.95), 'max': values.max()})
    write_csv(output_dir / 'distribution_summary.csv', summary)
    write_csv(output_dir / 'histogram_frequencies.csv', frequencies)
    print(f'Saved two figures, distribution summaries and bin frequencies to {output_dir}')
    for row in summary:
        print(f"{row['model']} {row['metric']}: N={row['count']}, mean={row['mean']:.4f}, "
              f"median={row['median']:.4f}, p95={row['p95']:.4f}")


if __name__ == '__main__':
    main()
