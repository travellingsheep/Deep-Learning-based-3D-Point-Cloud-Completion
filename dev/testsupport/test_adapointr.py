"""AdaPoinTr baseline checks: config, forward shapes, loss decomposition, shims.

Run from the repository root (CPU only, no CUDA extensions needed):
    python dev/testsupport/test_adapointr.py

The CUDA ``chamfer`` / ``pointnet2_ops`` extensions are replaced by the pure
PyTorch stand-ins in ``dev/testsupport/stubs`` (see their docstrings); the
production training path uses the real extensions.
"""

import sys
import unittest
from pathlib import Path

import torch
import yaml
from easydict import EasyDict

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'dev' / 'testsupport' / 'stubs'))
sys.path.insert(0, str(REPO_ROOT / 'PoinTr'))

import chamfer  # noqa: E402  (the CPU stand-in)
from pointnet2_ops import pointnet2_utils  # noqa: E402
from extensions.chamfer_dist import ChamferDistanceL1  # noqa: E402
from models.AdaPoinTr import AdaPoinTr  # noqa: E402
from models.Transformer_utils import index_points, knn_point  # noqa: E402

CONFIG_PATH = REPO_ROOT / 'PoinTr' / 'cfgs' / 'PCN_models' / 'AdaPoinTr.yaml'


def tiny_config(num_query=8, num_points=64):
    """A 10k-parameter AdaPoinTr configuration for fast CPU tests."""
    encoder = {
        'embed_dim': 16, 'depth': 1, 'num_heads': 2, 'k': 3, 'n_group': 1,
        'mlp_ratio': 2.0, 'block_style_list': ['attn-graph'],
        'combine_style': 'concat',
    }
    decoder = {
        'embed_dim': 16, 'depth': 1, 'num_heads': 2, 'k': 3, 'n_group': 1,
        'mlp_ratio': 2.0,
        'self_attn_block_style_list': ['attn-graph'],
        'self_attn_combine_style': 'concat',
        'cross_attn_block_style_list': ['attn-graph'],
        'cross_attn_combine_style': 'concat',
    }
    return EasyDict({
        'NAME': 'AdaPoinTr',
        'num_query': num_query,
        'num_points': num_points,
        'center_num': [16, 8],
        'global_feature_dim': 256,
        'encoder_type': 'graph',
        'decoder_type': 'fc',
        'encoder_config': encoder,
        'decoder_config': decoder,
    })


class AdaPoinTrConfigTests(unittest.TestCase):
    def setUp(self):
        with open(CONFIG_PATH, 'r', encoding='utf-8') as handle:
            self.raw = yaml.safe_load(handle)
        self.model = self.raw['model']

    def test_matches_upstream_pcn_recipe(self):
        self.assertEqual(self.model['num_query'], 512)
        self.assertEqual(self.model['num_points'], 16384)
        self.assertEqual(self.model['center_num'], [512, 256])
        self.assertEqual(self.model['global_feature_dim'], 1024)
        self.assertEqual(self.model['decoder_type'], 'fc')
        self.assertEqual(self.model['encoder_config']['embed_dim'], 384)
        self.assertEqual(self.model['encoder_config']['depth'], 6)
        self.assertEqual(self.model['encoder_config']['num_heads'], 6)
        self.assertEqual(self.model['decoder_config']['depth'], 8)
        self.assertEqual(self.model['encoder_config']['block_style_list'][0], 'attn-graph')

    def test_optimisation_settings(self):
        self.assertEqual(self.raw['optimizer']['type'], 'AdamW')
        self.assertAlmostEqual(self.raw['optimizer']['kwargs']['lr'], 1e-4)
        self.assertAlmostEqual(self.raw['optimizer']['kwargs']['weight_decay'], 5e-4)
        self.assertEqual(self.raw['scheduler']['kwargs']['decay_step'], 21)
        self.assertAlmostEqual(self.raw['scheduler']['kwargs']['lr_decay'], 0.9)
        self.assertEqual(self.raw['bnmscheduler']['type'], 'Lambda')
        self.assertEqual(self.raw['total_bs'], 16)
        self.assertEqual(self.raw['step_per_update'], 1)
        self.assertEqual(self.raw['max_epoch'], 600)
        self.assertEqual(self.raw['consider_metric'], 'CDL1')

    def test_dataset_uses_our_val_split(self):
        self.assertEqual(self.raw['dataset']['train']['others']['subset'], 'train')
        # Our convention: validate on 'val' (upstream uses 'test').
        self.assertEqual(self.raw['dataset']['val']['others']['subset'], 'val')
        self.assertEqual(self.raw['dataset']['test']['others']['subset'], 'test')

    def test_query_factor_is_integral(self):
        self.assertEqual(self.model['num_points'] % self.model['num_query'], 0)
        self.assertEqual(self.model['num_points'] // self.model['num_query'], 32)


class AdaPoinTrModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.config = tiny_config()
        cls.model = AdaPoinTr(cls.config)
        cls.partial = torch.rand(2, 64, 3)

    def test_factor_and_decoder_step(self):
        self.assertEqual(self.model.factor, 8)  # 64 points / 8 queries
        self.assertEqual(self.model.decode_head.step, 8)

    def test_train_forward_shapes(self):
        self.model.train()
        pred_coarse, denoised_coarse, denoised_fine, pred_fine = self.model(self.partial)
        self.assertEqual(tuple(pred_coarse.shape), (2, 8, 3))
        self.assertEqual(tuple(denoised_coarse.shape), (2, 64, 3))
        self.assertEqual(tuple(denoised_fine.shape), (2, 64 * 8, 3))
        self.assertEqual(tuple(pred_fine.shape), (2, 64, 3))

    def test_eval_forward_shapes(self):
        self.model.eval()
        with torch.no_grad():
            coarse, fine = self.model(self.partial)
        self.assertEqual(tuple(coarse.shape), (2, 8, 3))
        self.assertEqual(tuple(fine.shape), (2, 64, 3))

    def test_get_loss_matches_manual_computation(self):
        self.model.train()
        gt = torch.rand(2, 64, 3)
        ret = self.model(self.partial)
        loss_denoised, loss_recon = self.model.get_loss(ret, gt)

        pred_coarse, denoised_coarse, denoised_fine, pred_fine = ret
        chamfer_l1 = ChamferDistanceL1()
        idx = knn_point(self.model.factor, gt, denoised_coarse)
        denoised_target = index_points(gt, idx).reshape(gt.size(0), -1, 3)
        expected_denoised = chamfer_l1(denoised_fine, denoised_target) * 0.5
        expected_recon = chamfer_l1(pred_coarse, gt) + chamfer_l1(pred_fine, gt)

        torch.testing.assert_close(loss_denoised, expected_denoised)
        torch.testing.assert_close(loss_recon, expected_recon)
        self.assertTrue(torch.isfinite(loss_denoised) and torch.isfinite(loss_recon))

    def test_get_loss_backward_reaches_both_heads(self):
        self.model.train()
        gt = torch.rand(2, 64, 3)
        loss_denoised, loss_recon = self.model.get_loss(self.model(self.partial), gt)
        (loss_denoised + loss_recon).backward()
        heads = [p for name, p in self.model.named_parameters()
                 if name.startswith('decode_head') or name.startswith('base_model')]
        self.assertTrue(heads)
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in heads))
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())


class ChamferShimTests(unittest.TestCase):
    def test_backward_matches_cuda_kernel_formula(self):
        """The shim must reproduce chamfer_cuda_backward, not autograd.

        PoinTr/extensions/chamfer_dist/chamfer.cu launches the gradient kernel
        twice: xyz1 receives 2*(x1 - x2[idx1])*grad_dist1 only, xyz2 receives
        2*(x2 - x1[idx2])*grad_dist2 only.  The cross terms that autograd would
        add are deliberately absent, so autograd is not a valid reference.
        """
        torch.manual_seed(0)
        xyz1 = torch.rand(1, 6, 3)
        xyz2 = torch.rand(1, 5, 3)
        dist1, dist2, idx1, idx2 = chamfer.forward(xyz1, xyz2)
        grad_dist1 = torch.full_like(dist1, 1.0 / dist1.numel())
        grad_dist2 = torch.full_like(dist2, 1.0 / dist2.numel())

        nearest1 = torch.gather(xyz2, 1, idx1.unsqueeze(-1).expand(-1, -1, 3))
        nearest2 = torch.gather(xyz1, 1, idx2.unsqueeze(-1).expand(-1, -1, 3))
        expected1 = 2.0 * (xyz1 - nearest1) * grad_dist1.unsqueeze(-1)
        expected2 = 2.0 * (xyz2 - nearest2) * grad_dist2.unsqueeze(-1)

        grad1_shim, grad2_shim = chamfer.backward(
            xyz1, xyz2, idx1, idx2, grad_dist1, grad_dist2)
        torch.testing.assert_close(grad1_shim, expected1)
        torch.testing.assert_close(grad2_shim, expected2)

    def test_backward_vanishes_at_coincident_clouds(self):
        xyz1 = torch.tensor([[[0.5, 0.5, 0.5], [1.0, 1.0, 1.0]]])
        dist1, dist2, idx1, idx2 = chamfer.forward(xyz1, xyz1.clone())
        self.assertTrue((dist1 == 0).all() and (dist2 == 0).all())
        grad1, grad2 = chamfer.backward(
            xyz1, xyz1.clone(), idx1, idx2, torch.ones_like(dist1), torch.ones_like(dist2))
        self.assertTrue(torch.all(grad1 == 0) and torch.all(grad2 == 0))

    def test_forward_returns_squared_distances(self):
        xyz1 = torch.tensor([[[0.0, 0.0, 0.0]]])
        xyz2 = torch.tensor([[[3.0, 4.0, 0.0]]])
        dist1, dist2, _, _ = chamfer.forward(xyz1, xyz2)
        self.assertAlmostEqual(dist1.item(), 25.0, places=6)
        self.assertAlmostEqual(dist2.item(), 25.0, places=6)

    def test_three_nn_and_interpolate(self):
        xyz = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
        new_xyz = torch.tensor([[[0.1, 0.0, 0.0]]])
        distance, idx = pointnet2_utils.three_nn(xyz, new_xyz)
        self.assertEqual(idx.shape, (1, 1, 3))
        self.assertAlmostEqual(distance[0, 0, 0].item(), 0.1, places=5)
        features = torch.tensor([[[10.0, 20.0, 30.0]]])
        weight = torch.tensor([[[1.0, 0.0, 0.0]]])
        interpolated = pointnet2_utils.three_interpolate(features, idx, weight)
        self.assertAlmostEqual(interpolated[0, 0, 0].item(), 10.0, places=5)

    def test_furthest_point_sample_is_deterministic(self):
        torch.manual_seed(0)
        points = torch.rand(2, 16, 3)
        idx_a = pointnet2_utils.furthest_point_sample(points, 4)
        idx_b = pointnet2_utils.furthest_point_sample(points, 4)
        torch.testing.assert_close(idx_a, idx_b)
        self.assertEqual(tuple(idx_a.shape), (2, 4))
        self.assertTrue((idx_a[:, 0] == 0).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
