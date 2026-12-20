"""Export fixed PCN high-performing test examples for the offline viewer."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from plotly.offline import get_plotlyjs


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
PROJECT = WORKSPACE / 'Deep-Learning-based-3D-Point-Cloud-Completion'
SCORES = PROJECT / 'results/model_comparison/all_models/all_sample_scores.csv'
MODELS = ('PCN', 'PCN_no_bn', 'PCN_bn', 'FoldingNet',
          'OriginalFoldingNet', 'PoinTr', 'AdaPoinTr')
CATEGORIES = {
    '02691156': '飞机', '02933112': '柜子', '02958343': '汽车',
    '03001627': '椅子', '03636649': '灯', '04256520': '沙发',
    '04379243': '桌子', '04530566': '船',
}
# One-based PCN CD-L1 ranks chosen after inspecting GT silhouettes.
RANKS = {
    '02691156': (1, 73, 80), '02933112': (2, 6, 34),
    '02958343': (2, 4, 20), '03001627': (1, 34, 46),
    '03636649': (4, 13, 23), '04256520': (5, 9, 18),
    '04379243': (1, 28, 34), '04530566': (8, 17, 34),
}
SHARED_KEYS = ('input', 'gt', 'input_sample_indices', 'input_valid_mask')
METRICS = ('cd_l1_x1000', 'cd_l2_x1000', 'fscore', 'precision',
           'recall', 'emd_x1000')


def export_points(path, points):
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError(f'Invalid point cloud: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    points.astype('<f4').tofile(path)
    return {'url': path.relative_to(ROOT / 'static').as_posix(),
            'count': len(points)}


def build():
    with SCORES.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    identities = {(r['taxonomy_id'], r['model_id'], r['view_id']) for r in rows}
    if len(rows) != 1200 or len(identities) != 1200:
        raise ValueError('Expected 1200 distinct shared test samples')

    manifest = {
        'selection': 'PCN CD-L1 ranks, three distinct GT shapes per class.',
        'selection_metric': 'pcn_cd_l1_x1000',
        'source_scores': SCORES.relative_to(WORKSPACE).as_posix(),
        'source_scores_sha256': hashlib.sha256(SCORES.read_bytes()).hexdigest(),
        'models': list(MODELS), 'categories': [],
        'format': 'little-endian float32, interleaved x/y/z; original coordinates',
    }
    for taxonomy, label in CATEGORIES.items():
        group = sorted((r for r in rows if r['taxonomy_id'] == taxonomy),
                       key=lambda r: (float(r['pcn_cd_l1_x1000']),
                                      r['model_id'], r['view_id']))
        if len(group) != 150:
            raise ValueError(f'{taxonomy}: expected 150 test samples')
        category = {'id': taxonomy, 'label': label, 'samples': []}
        for rank in RANKS[taxonomy]:
            row = group[rank - 1]
            sample_id = f"{taxonomy}_{row['model_id']}__view_{row['view_id']}"
            folder = ROOT / 'static/data' / sample_id
            sample = {
                'id': sample_id, 'rank': rank,
                'label': f'PCN #{rank:02d}',
                'model_id': row['model_id'], 'view_id': row['view_id'],
                'pcn_cd_l1_x1000': float(row['pcn_cd_l1_x1000']),
                'predictions': {},
            }
            shared = None
            clouds = []
            for model in MODELS:
                source = (PROJECT / 'PoinTr' / row[model.lower() + '_pointcloud_path']).resolve()
                with np.load(source, allow_pickle=False) as saved:
                    current = {key: saved[key].copy() for key in SHARED_KEYS}
                    prediction = saved['prediction'].copy()
                if shared is None:
                    shared = current
                    valid_input = shared['input'][shared['input_valid_mask'].astype(bool)]
                    sample['input'] = export_points(folder / 'input.bin', valid_input)
                    sample['gt'] = export_points(folder / 'gt.bin', shared['gt'])
                    clouds.extend((valid_input, shared['gt']))
                elif any(not np.array_equal(shared[key], current[key]) for key in SHARED_KEYS):
                    raise ValueError(f'{sample_id}: {model} input/GT/sampling differs')
                if prediction.shape != (16384, 3) or shared['gt'].shape != (16384, 3):
                    raise ValueError(f'{sample_id}: unexpected prediction/GT count')
                item = export_points(folder / f'{model}.bin', prediction)
                item['metrics'] = {metric: float(row[model.lower() + '_' + metric])
                                   for metric in METRICS}
                item['source'] = source.relative_to(WORKSPACE).as_posix()
                item['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
                sample['predictions'][model] = item
                clouds.append(prediction)
            joined = np.concatenate(clouds)
            low, high = joined.min(axis=0), joined.max(axis=0)
            center = (low + high) / 2
            radius = float((high - low).max()) * 0.56
            sample['axis_ranges'] = [[float(c - radius), float(c + radius)] for c in center]
            sample['shared_input_gt_verified'] = True
            category['samples'].append(sample)
            print(f"{label} / {rank}: {row['model_id']} | PCN CD-L1 x1000 = {sample['pcn_cd_l1_x1000']:.4f}")
        manifest['categories'].append(category)

    vendor = ROOT / 'static/vendor'
    vendor.mkdir(parents=True, exist_ok=True)
    (vendor / 'plotly.min.js').write_text(get_plotlyjs(), encoding='utf-8')
    output = ROOT / 'static/data/manifest.json'
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
                      encoding='utf-8')
    print(f'Exported 24 samples / 168 predictions to {output}')


if __name__ == '__main__':
    build()
