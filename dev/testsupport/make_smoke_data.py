"""Generate a tiny synthetic PCN dataset for the CPU smoke test.

Layout (all paths relative to the repository root)::

    dev/pcn_smoke_data/<split>/partial/<taxonomy_id>/<model_id>/<view>.pcd
    dev/pcn_smoke_data/<split>/complete/<taxonomy_id>/<model_id>.pcd

* every complete cloud has exactly ``--num_points`` points (default 16384);
* every partial cloud has between 283 and 2047 points (the real PCN range),
  clipped to ``num_points - 1`` when the complete cloud is smaller;
* one partial cloud of every category contains the true origin ``(0, 0, 0)`` so
  the smoke test can verify that the metric code never drops it.

The generator is deterministic: rerunning it produces byte-identical data.

The AdaPoinTr CPU smoke test needs a smaller ground truth (its ``get_loss``
compares 16k prediction points with 16k GT points, which is too slow on CPU), so
it generates ``dev/adapointr_smoke_data`` with ``--num_points 1024``.
"""

import json
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))


def _rng(*parts):
    key = '|'.join(str(part) for part in parts).encode('utf-8')
    import hashlib
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')
    return np.random.default_rng(seed)


def _complete_cloud(taxonomy_id, model_id, n=16384):
    rng = _rng('complete', taxonomy_id, model_id)
    # Points on a sphere of radius 0.5, slightly squashed per category so the
    # categories differ from each other.
    axis = int(taxonomy_id) % 3
    scale = np.ones(3)
    scale[axis] = 0.7
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    costheta = rng.uniform(-1.0, 1.0, n)
    theta = np.arccos(costheta)
    points = np.stack([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ], axis=1)
    points = points * scale * 0.5
    # A small deterministic surface offset so not every point lies on the sphere.
    points += rng.normal(0.0, 0.002, size=points.shape)
    return points.astype(np.float64)


def _partial_cloud(complete, taxonomy_id, model_id, add_origin):
    rng = _rng('partial', taxonomy_id, model_id)
    count = 283 + int(rng.integers(0, 1700))
    count = min(count, complete.shape[0] - 1)
    indices = rng.permutation(complete.shape[0])[:count]
    partial = complete[indices].copy()
    if add_origin:
        # Make sure a real, valid point sits exactly at the origin.
        partial[0] = np.array([0.0, 0.0, 0.0])
    return partial


def _write_pcd(path, points):
    import open3d as o3d
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    o3d.io.write_point_cloud(path, cloud, write_ascii=True, compressed=False)


def build(category_file, output_root, num_points=16384):
    with open(category_file, 'r', encoding='utf-8') as handle:
        categories = json.load(handle)
    written = 0
    for category in categories:
        taxonomy_id = category['taxonomy_id']
        for split in ('train', 'val', 'test'):
            model_ids = category[split]
            for position, model_id in enumerate(model_ids):
                complete = _complete_cloud(taxonomy_id, model_id, n=num_points)
                complete_path = os.path.join(
                    output_root, split, 'complete', taxonomy_id, '%s.pcd' % model_id)
                _write_pcd(complete_path, complete)
                written += 1

                views = 8 if split == 'train' else 1
                for view in range(views):
                    partial = _partial_cloud(complete, taxonomy_id, model_id,
                                             add_origin=(position == 0))
                    partial_path = os.path.join(
                        output_root, split, 'partial', taxonomy_id, model_id,
                        '%02d.pcd' % view)
                    _write_pcd(partial_path, partial)
                    written += 1
    print('wrote %d point cloud files under %s' % (written, output_root))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--category_file',
                        default=os.path.join(REPO_ROOT, 'dev', 'pcn_smoke', 'PCN.json'))
    parser.add_argument('--output_root',
                        default=os.path.join(REPO_ROOT, 'dev', 'pcn_smoke_data'))
    parser.add_argument('--num_points', type=int, default=16384,
                        help='number of points in every complete cloud')
    cli_args = parser.parse_args()
    build(cli_args.category_file, cli_args.output_root, num_points=cli_args.num_points)
