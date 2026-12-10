"""Unit tests for OriginalFoldingNet (Yang et al., CVPR 2018) and its paper loss.

Run from the repository root (CPU only, no CUDA extensions needed):
    python dev/testsupport/test_original_foldingnet.py
"""

import os
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTDEPS_DIR = REPO_ROOT / 'dev' / '_testdeps'
if TESTDEPS_DIR.is_dir():
    sys.path.insert(0, str(TESTDEPS_DIR))
sys.path.insert(0, str(REPO_ROOT / 'dev' / 'testsupport' / 'stubs'))
sys.path.insert(0, str(REPO_ROOT / 'PoinTr'))

from easydict import EasyDict  # noqa: E402


def _install_exact_cpu_chamfer_if_needed():
    """Provide an exact pure-PyTorch ``chamfer`` module on CPU-only machines.

    Matches ``PoinTr/extensions/chamfer_dist/chamfer.cu`` (including both
    cross-term scatter-adds in ``chamfer_cuda_backward``), which is required
    to test both branches of FoldingNet's max-Chamfer loss on CPU.
    """
    if torch.cuda.is_available():
        try:
            import chamfer as _cuda_chamfer  # noqa: F401
            if not str(getattr(_cuda_chamfer, '__file__', '')).startswith(
                str(REPO_ROOT / 'dev' / 'testsupport' / 'stubs')
            ):
                return
        except ImportError:
            pass

    def _forward(xyz1, xyz2):
        dist = torch.cdist(xyz1, xyz2, p=2).pow(2)
        dist1, idx1 = dist.min(dim=2)
        dist2, idx2 = dist.min(dim=1)
        return dist1, dist2, idx1, idx2

    def _backward(xyz1, xyz2, idx1, idx2, grad_dist1, grad_dist2):
        idx1_exp = idx1.unsqueeze(-1).expand(-1, -1, 3)
        idx2_exp = idx2.unsqueeze(-1).expand(-1, -1, 3)
        neighbor1 = torch.gather(xyz2, 1, idx1_exp)
        neighbor2 = torch.gather(xyz1, 1, idx2_exp)

        diff1 = 2.0 * (xyz1 - neighbor1) * grad_dist1.unsqueeze(-1)
        diff2 = 2.0 * (xyz2 - neighbor2) * grad_dist2.unsqueeze(-1)

        grad_xyz1 = diff1.clone()
        grad_xyz1.scatter_add_(1, idx2_exp, -diff2)

        grad_xyz2 = diff2.clone()
        grad_xyz2.scatter_add_(1, idx1_exp, -diff1)
        return grad_xyz1, grad_xyz2

    mod = types.ModuleType('chamfer')
    mod.forward = _forward
    mod.backward = _backward
    sys.modules['chamfer'] = mod


_install_exact_cpu_chamfer_if_needed()

try:
    import open3d  # noqa: F401
except ImportError:
    sys.modules.setdefault('open3d', types.ModuleType('open3d'))

from extensions.chamfer_dist import ChamferDistanceL1Max  # noqa: E402
from models.OriginalFoldingNet import (  # noqa: E402
    OriginalFoldingNet,
    _compute_knn_and_covariance,
    _local_graph_max_pool,
)
from tools import builder  # noqa: E402
from utils.config import cfg_from_yaml_file  # noqa: E402

CONFIG_PATH = REPO_ROOT / 'PoinTr' / 'cfgs' / 'PCN_models' / 'OriginalFoldingNet.yaml'


def small_config(**overrides):
    cfg = {
        'NAME': 'OriginalFoldingNet',
        'num_pred': 64,
        'encoder_channel': 512,
        'k': 8,
        'grid_range': 0.3,
        'symmetric_graph': True,
        'include_self_in_pool': False,
        'mask_zero_points': False,
        'loss_type': 'cd_l1_max',
        'loss_eps': 1e-6,
    }
    cfg.update(overrides)
    return EasyDict(cfg)


class OriginalFoldingNetConfigAndBuilderTests(unittest.TestCase):
    def test_yaml_config_matches_paper_and_builds_cleanly(self):
        prev_cwd = os.getcwd()
        try:
            os.chdir(REPO_ROOT / 'PoinTr')
            config = cfg_from_yaml_file(str(CONFIG_PATH))
        finally:
            os.chdir(prev_cwd)

        # Optimizer & fixed LR schedule aligned with paper Section 4.1 & MERL common.py
        self.assertEqual(config.optimizer.type, 'Adam')
        self.assertAlmostEqual(config.optimizer.kwargs.lr, 1e-4)
        self.assertEqual(list(config.optimizer.kwargs.betas), [0.9, 0.999])
        self.assertAlmostEqual(config.optimizer.kwargs.weight_decay, 1e-6)
        self.assertEqual(config.scheduler.type, 'StepLR')
        self.assertEqual(config.scheduler.kwargs.gamma, 1.0)
        self.assertEqual(config.total_bs, 16)
        self.assertEqual(config.max_epoch, 300)
        self.assertEqual(config.consider_metric, 'CDL1')

        # Model hyperparameters
        self.assertEqual(config.model.NAME, 'OriginalFoldingNet')
        self.assertEqual(config.model.num_pred, 16384)
        self.assertEqual(config.model.encoder_channel, 512)
        self.assertEqual(config.model.k, 16)
        self.assertAlmostEqual(config.model.grid_range, 0.3)
        self.assertTrue(config.model.symmetric_graph)
        self.assertFalse(config.model.mask_zero_points)
        self.assertEqual(config.model.loss_type, 'cd_l1_max')

        # Build through registry & builder
        model = builder.model_builder(config.model)
        self.assertIsInstance(model, OriginalFoldingNet)
        self.assertEqual(model.grid_size, 128)
        self.assertEqual(tuple(model.folding_grid.shape), (1, 16384, 2))
        self.assertAlmostEqual(model.folding_grid.min().item(), -0.3, places=5)
        self.assertAlmostEqual(model.folding_grid.max().item(), 0.3, places=5)

        # Original FoldingNet uses no BatchNorm anywhere
        bn_layers = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
        self.assertEqual(len(bn_layers), 0)

        # Paper Section 4.6 reports 1.05e6 parameters for the 2-stage folding decoder
        decoder_params = sum(p.numel() for p in list(model.folding1.parameters()) + list(model.folding2.parameters()))
        self.assertEqual(decoder_params, 1_056_262)

        # Optimizer + fixed LR scheduler check
        optimizer = builder.build_optimizer(model, config)
        scheduler = builder.build_scheduler(model, optimizer, config)
        for _ in range(50):
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], 1e-4)

    def test_invalid_configs_raise(self):
        with self.assertRaises(ValueError):
            OriginalFoldingNet(small_config(num_pred=1000))
        with self.assertRaises(ValueError):
            OriginalFoldingNet(small_config(loss_type='unknown_loss'))


class OriginalFoldingNetMathTests(unittest.TestCase):
    def test_local_covariance_matches_numpy_cov(self):
        torch.manual_seed(0)
        xyz = torch.randn(2, 32, 3, dtype=torch.float64)
        k = 8
        idx, cov, valid_mask, edge_valid = _compute_knn_and_covariance(xyz, k=k, mask_zero_points=False)
        self.assertIsNone(valid_mask)
        self.assertIsNone(edge_valid)
        self.assertEqual(tuple(idx.shape), (2, 32, k))
        self.assertEqual(tuple(cov.shape), (2, 32, 9))

        # Brute-force reference matching np.cov(pts[nbs].T, ddof=1) from MERL prepare_data.py
        # (uses elementwise outer product to avoid Windows Anaconda MKL/Torch OpenMP DLL clash)
        xyz_np = xyz.numpy()
        for b in range(2):
            pts = xyz_np[b]
            dmat = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
            np.fill_diagonal(dmat, np.inf)
            for i in range(32):
                nbs = np.argsort(dmat[i])[:k]
                centered = pts[nbs] - pts[nbs].mean(axis=0, keepdims=True)
                expected_cov = (centered[:, :, None] * centered[:, None, :]).sum(axis=0) / (k - 1)
                np.testing.assert_allclose(cov[b, i].numpy(), expected_cov.reshape(-1), rtol=1e-5, atol=1e-6)

    def test_symmetric_graph_max_pool_matches_reference(self):
        torch.manual_seed(1)
        bs, n, k, c = 2, 16, 4, 6
        xyz = torch.randn(bs, n, 3)
        x = torch.relu(torch.randn(bs, n, c))
        idx, _, _, _ = _compute_knn_and_covariance(xyz, k=k, mask_zero_points=False)

        pooled = _local_graph_max_pool(x, idx, symmetric=True, include_self=False)

        # Brute-force symmetric adjacency reference
        expected = torch.empty_like(x)
        for b in range(bs):
            adj = [set() for _ in range(n)]
            for i in range(n):
                for j in idx[b, i].tolist():
                    adj[i].add(j)
                    adj[j].add(i)
            for i in range(n):
                nbrs = sorted(adj[i])
                expected[b, i] = x[b, nbrs].max(dim=0).values

        torch.testing.assert_close(pooled, expected)

    def test_encoder_permutation_invariance(self):
        torch.manual_seed(2)
        model = OriginalFoldingNet(small_config(k=8)).eval()
        xyz = torch.randn(2, 48, 3)
        perm = torch.randperm(48)
        xyz_perm = xyz[:, perm, :]

        with torch.no_grad():
            code1 = model.encode(xyz)
            code2 = model.encode(xyz_perm)

        torch.testing.assert_close(code1, code2, atol=1e-5, rtol=1e-5)

    def test_paper_loss_exact_and_both_max_branches_have_gradients(self):
        # Sample 0: pred has an outlier far from gt -> mean(pred->gt) > mean(gt->pred)
        # Sample 1: gt has an outlier far from pred -> mean(gt->pred) > mean(pred->gt)
        pred = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            ],
            dtype=torch.float64,
            requires_grad=True,
        )
        gt = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            ],
            dtype=torch.float64,
        )

        eps = 1e-6
        criterion = ChamferDistanceL1Max(eps=eps)
        loss = criterion(pred, gt)

        # Brute-force reference for Eq. (1) with eps=1e-6
        dmat_sq = torch.cdist(pred, gt, p=2).pow(2)
        d_p2g = torch.sqrt(dmat_sq.min(dim=2).values + eps).mean(dim=1)
        d_g2p = torch.sqrt(dmat_sq.min(dim=1).values + eps).mean(dim=1)
        self.assertGreater(d_p2g[0].item(), d_g2p[0].item())
        self.assertGreater(d_g2p[1].item(), d_p2g[1].item())
        expected_loss = torch.maximum(d_p2g, d_g2p).mean()
        torch.testing.assert_close(loss, expected_loss)

        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        # Both sample 0 (d1>d2) and sample 1 (d2>d1) must receive non-zero gradients
        self.assertGreater(pred.grad[0].abs().sum().item(), 0.0)
        self.assertGreater(pred.grad[1].abs().sum().item(), 0.0)

        # Finite-difference gradient check via torch.autograd.gradcheck
        pred_gc = torch.tensor(
            [
                [[0.1, -0.2, 0.3], [4.5, 0.1, -0.2]],
                [[0.2, 0.3, -0.1], [0.9, -0.4, 0.2]],
            ],
            dtype=torch.float64,
            requires_grad=True,
        )
        gt_gc = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [1.0, 0.2, 0.1]],
                [[0.0, 0.0, 0.0], [5.0, 0.1, 0.2]],
            ],
            dtype=torch.float64,
        )
        self.assertTrue(torch.autograd.gradcheck(lambda p: criterion(p, gt_gc), (pred_gc,), eps=1e-6, atol=1e-4))


class OriginalFoldingNetZeroMaskAndStepTests(unittest.TestCase):
    def test_mask_zero_points_invariance_and_edge_cases(self):
        torch.manual_seed(3)
        model = OriginalFoldingNet(small_config(k=8, mask_zero_points=True)).eval()

        valid_pts = torch.randn(1, 20, 3) + 0.5  # strictly non-zero
        padded_small = torch.cat([valid_pts, torch.zeros(1, 4, 3)], dim=1)
        padded_large = torch.cat([valid_pts, torch.zeros(1, 28, 3)], dim=1)

        with torch.no_grad():
            code_clean = model.encode(valid_pts)
            code_small = model.encode(padded_small)
            code_large = model.encode(padded_large)

        torch.testing.assert_close(code_clean, code_small, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(code_clean, code_large, atol=1e-5, rtol=1e-5)

        # Edge cases: fewer than k valid points, single valid point, and all-zero sample
        model.train()
        edge_batch = torch.zeros(3, 12, 3)
        edge_batch[0, :3] = torch.randn(3, 3) + 1.0  # fewer than k=8 valid points
        edge_batch[1, :1] = torch.tensor([[0.4, -0.2, 0.7]])  # single valid point
        # edge_batch[2] is entirely zeros
        fd1, fd2 = model(edge_batch)
        gt = torch.randn(3, 64, 3)
        sparse_loss, dense_loss = model.get_loss((fd1, fd2), gt)
        (sparse_loss + dense_loss).backward()

        self.assertTrue(torch.isfinite(fd1).all())
        self.assertTrue(torch.isfinite(fd2).all())
        self.assertTrue(torch.isfinite(dense_loss).all())
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f'Missing grad for {name}')
            self.assertTrue(torch.isfinite(param.grad).all(), f'Non-finite grad for {name}')

    def test_forward_backward_and_loss_variants(self):
        for loss_type in ('cd_l1_max', 'cd_l1', 'cd_l2'):
            with self.subTest(loss_type=loss_type):
                torch.manual_seed(4)
                model = OriginalFoldingNet(small_config(loss_type=loss_type)).train()
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-6)

                partial = torch.randn(2, 32, 3)
                gt = torch.randn(2, 64, 3)
                ret = model(partial)
                self.assertEqual(len(ret), 2)
                self.assertEqual(tuple(ret[0].shape), (2, 64, 3))
                self.assertEqual(tuple(ret[1].shape), (2, 64, 3))

                sparse_loss, dense_loss = model.get_loss(ret, gt, epoch=0)
                self.assertEqual(sparse_loss.item(), 0.0)
                self.assertGreater(dense_loss.item(), 0.0)

                total_loss = sparse_loss + dense_loss
                optimizer.zero_grad()
                total_loss.backward()
                for name, param in model.named_parameters():
                    self.assertIsNotNone(param.grad, f'Missing grad for {name}')
                    self.assertTrue(torch.isfinite(param.grad).all(), f'Non-finite grad for {name}')

                before = model.folding2[-1].weight.detach().clone()
                optimizer.step()
                after = model.folding2[-1].weight.detach()
                self.assertFalse(torch.equal(before, after))

    def test_full_pcn_output_shape_cpu(self):
        torch.manual_seed(5)
        model = OriginalFoldingNet(small_config(num_pred=16384, k=16)).eval()
        partial = torch.randn(1, 128, 3)
        with torch.no_grad():
            fd1, fd2 = model(partial)
        self.assertEqual(tuple(fd1.shape), (1, 16384, 3))
        self.assertEqual(tuple(fd2.shape), (1, 16384, 3))
        self.assertTrue(torch.isfinite(fd2).all())


if __name__ == '__main__':
    unittest.main()
