"""CPU smoke test for ``tools/inference.py``.

* creates two synthetic point clouds (3000 points and 500 points, the latter
  containing a real point at the origin);
* runs the inference CLI twice to prove the deterministic 2048-point sampling;
* checks the saved ``sample.npz`` layout matches ``sample_arrays.md``
  (input/coarse/prediction only, no gt) and that
  ``input[i] == loaded[indices[i]]``.

Run from ``PoinTr/``:

    python ../dev/testsupport/smoke_inference.py
"""
import os
import sys

import numpy as np
import open3d as o3d
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
WORK = os.path.join(REPO_ROOT, 'dev', '_tmp', 'inference')
CKPT = os.path.join('experiments', 'PCN_smoke_cpu', 'pcn_smoke', 'smoke', 'ckpt-last.pth')
CONFIG = os.path.join('..', 'dev', 'pcn_smoke', 'PCN_smoke_cpu.yaml')

# PCN builds ``folding_seed`` with a hard-coded ``.cuda()``; the CPU smoke test
# only needs the identity mapping.
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self


def make_clouds():
    os.makedirs(WORK, exist_ok=True)
    rng = np.random.default_rng(7)
    sphere = rng.normal(size=(3000, 3))
    sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
    sphere *= rng.uniform(0.5, 1.0, size=(3000, 1))
    o3d.io.write_point_cloud(os.path.join(WORK, 'cloud_3000.pcd'),
                             o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sphere)))
    small = rng.normal(size=(500, 3)) * 0.5
    small[0] = 0.0  # a real point at the origin must survive
    o3d.io.write_point_cloud(os.path.join(WORK, 'cloud_500.pcd'),
                             o3d.geometry.PointCloud(o3d.utility.Vector3dVector(small)))
    return sphere, small


def run_cli(pc_name):
    import tools.inference as inference
    sys.argv = [
        'inference.py', CONFIG, CKPT,
        '--pc', os.path.join(WORK, pc_name),
        '--out_pc_root', os.path.join(WORK, 'out'),
        '--device', 'cpu', '--seed', '0',
    ]
    inference.main()
    return os.path.join(WORK, 'out', os.path.splitext(pc_name)[0])


def check(name, condition, detail=''):
    if not condition:
        raise AssertionError('FAILED: %s %s' % (name, detail))


def verify(out_dir, raw):
    path = os.path.join(out_dir, 'sample.npz')
    with np.load(path) as npz:
        arrays = {key: npz[key] for key in npz.files}
    check('keys', sorted(arrays) == sorted(
        ['input', 'coarse', 'prediction', 'input_sample_indices', 'input_valid_mask']),
        sorted(arrays))
    check('input_shape', arrays['input'].shape == (2048, 3), arrays['input'].shape)
    check('no_gt', 'gt' not in arrays)
    indices = arrays['input_sample_indices']
    mask = arrays['input_valid_mask']
    check('indices_dtype', indices.dtype == np.int64 and mask.dtype == np.bool_)
    check('mask', np.array_equal(mask, indices >= 0))
    valid = indices[indices >= 0]
    check('index_range', valid.min() >= 0 and valid.max() < len(raw), (valid.min(), valid.max()))
    check('index_unique', len(valid) == len(np.unique(valid)))
    check('input_eq_raw', np.allclose(arrays['input'][:len(valid)], raw[valid], atol=1e-6),
          float(np.abs(arrays['input'][:len(valid)] - raw[valid]).max()))
    check('padding_zero', np.all(arrays['input'][len(valid):] == 0))
    return indices


def main():
    sphere, small = make_clouds()
    first = verify(run_cli('cloud_3000.pcd'), sphere)
    second = verify(run_cli('cloud_3000.pcd'), sphere)
    check('deterministic_indices', np.array_equal(first, second))
    check('sampled_all_points', len(first[first >= 0]) == 2048)

    small_indices = verify(run_cli('cloud_500.pcd'), small)
    check('small_keeps_order', np.array_equal(small_indices[:500], np.arange(500)))
    check('small_padding', np.all(small_indices[500:] == -1))
    print('inference smoke test passed (3000-point and 500-point clouds, deterministic indices).')


if __name__ == '__main__':
    main()
