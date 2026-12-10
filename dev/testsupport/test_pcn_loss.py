"""PCN-CD loss, BatchNorm switch, schedule, resume and training-log checks.

Run in the project's existing CUDA environment:
    python dev/testsupport/test_pcn_loss.py
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import yaml
from easydict import EasyDict

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'PoinTr'))

from models.PCN import PCN
from tools import builder, runner
from utils.exp_tracker import ModelConfigRegistry, record_training_history
from utils.metrics import Metrics


class LossProbe(torch.nn.Module):
    """Known losses and gradients for exercising the real training loop."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, xyz):
        return xyz

    def get_loss(self, ret, gt, epoch=0):
        return self.scale * 2, self.scale * 4

    def get_loss_weight(self, global_step):
        return PCN.get_loss_weight(global_step)


class PCNLossTests(unittest.TestCase):
    def test_schedule_boundaries(self):
        for step, expected in (
            (0, 0.01), (9999, 0.01), (10000, 0.01), (10001, 0.1),
            (19999, 0.1), (20000, 0.1), (20001, 0.5),
            (49999, 0.5), (50000, 0.5), (50001, 1.0),
        ):
            with self.subTest(step=step):
                self.assertEqual(PCN.get_loss_weight(step), expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA Chamfer extension')
    def test_loss_matches_euclidean_chamfer(self):
        model = PCN(SimpleNamespace(num_pred=64, encoder_channel=1024)).cuda()
        coarse = torch.tensor([[[0., 0., 0.]]], device='cuda', requires_grad=True)
        fine = torch.tensor([[[0., 2., 0.], [2., 2., 0.]]], device='cuda', requires_grad=True)
        gt = torch.tensor([[[1., 0., 0.], [3., 0., 0.]]], device='cuda')
        coarse_loss, fine_loss = model.get_loss((coarse, fine), gt)
        self.assertAlmostEqual(coarse_loss.item(), 1.5, places=6)
        distances = torch.cdist(fine, gt)
        expected = (distances.min(1).values.mean() + distances.min(2).values.mean()) / 2
        torch.testing.assert_close(fine_loss, expected)
        (coarse_loss + 0.01 * fine_loss).backward()
        self.assertTrue(torch.isfinite(coarse.grad).all())
        self.assertTrue(torch.isfinite(fine.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA model and Chamfer extension')
    def test_full_output_forward_backward(self):
        for use_bn in (True, False):
            with self.subTest(use_bn=use_bn):
                torch.manual_seed(7)
                model = PCN(SimpleNamespace(num_pred=16384, encoder_channel=1024,
                                            use_bn=use_bn)).cuda().train()
                optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
                outputs = model(torch.rand(2, 2048, 3, device='cuda'))
                self.assertEqual(tuple(outputs[0].shape), (2, 1024, 3))
                self.assertEqual(tuple(outputs[1].shape), (2, 16384, 3))
                gt = torch.rand(2, 16384, 3, device='cuda')
                coarse, fine = model.get_loss(outputs, gt)
                total = coarse + model.get_loss_weight(0) * fine
                total.backward()
                self.assertTrue(torch.isfinite(total))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))
                optimizer.step()

    @unittest.skipUnless(torch.cuda.is_available(), 'PCN constructor requires CUDA')
    def test_batchnorm_switch_and_model_metadata(self):
        yaml_path = REPO_ROOT / 'PoinTr' / 'cfgs' / 'PCN_models' / 'PCN.yaml'
        config = EasyDict(yaml.safe_load(yaml_path.read_text(encoding='utf-8'))['model'])
        self.assertIs(config.use_bn, True)
        legacy_model = PCN(SimpleNamespace(num_pred=16384, encoder_channel=1024))
        for use_bn in (True, False):
            with self.subTest(use_bn=use_bn):
                config.use_bn = use_bn
                model = PCN(config)
                bn_count = sum(isinstance(layer, torch.nn.BatchNorm1d) for layer in model.modules())
                self.assertEqual(bn_count, 4 if use_bn else 0)
                if use_bn:
                    model.load_state_dict(legacy_model.state_dict(), strict=True)
                with tempfile.TemporaryDirectory() as tmp:
                    registry = ModelConfigRegistry(tmp, 'bn_test', config)
                    metadata = json.loads(registry.path.read_text(encoding='utf-8'))
                    self.assertIs(metadata['model']['use_bn'], use_bn)

    def _run_probe(self, model_name, start_epoch, step_per_update=1, batch_count=3):
        with tempfile.TemporaryDirectory() as tmp:
            model = LossProbe().cuda()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
            gradients = []
            optimizer.register_step_pre_hook(
                lambda opt, args, kwargs: gradients.append(model.scale.grad.item()))
            args = SimpleNamespace(
                log_name='pcn_loss_test', use_gpu=True, local_rank=0,
                distributed=False, resume=start_epoch > 0, start_ckpts=None,
                experiment_path=tmp, exp_name='pcn_loss_test', val_freq=1,
                save_freq=0,
            )
            config = EasyDict(
                model={'NAME': model_name},
                dataset={'train': {'_base_': {'NAME': 'PCN', 'N_POINTS': 2, 'CARS': False}},
                         'val': {}},
                scheduler={'type': 'StepLR'}, consider_metric='CDL1',
                step_per_update=step_per_update, max_epoch=start_epoch,
            )
            metrics = Metrics('CDL1', {})
            if args.resume:
                builder.save_checkpoint(torch.nn.DataParallel(model), optimizer,
                                        start_epoch - 1, metrics, metrics, 'ckpt-last', args)
            batches = [('category', 'model', (torch.ones(1, 2, 3), torch.ones(1, 2, 3)))
                       for _ in range(batch_count)]
            writer = Mock()
            with patch.object(builder, 'dataset_builder', return_value=(None, batches)), \
                    patch.object(builder, 'model_builder', return_value=model), \
                    patch.object(builder, 'build_optimizer', return_value=optimizer), \
                    patch.object(builder, 'build_scheduler', return_value=Mock()), \
                    patch.object(runner, 'validate', return_value=metrics), \
                    patch.object(runner, 'ModelConfigRegistry'), \
                    patch.object(runner, 'print_log'):
                runner.run_net(args, config, train_writer=writer)
            with open(Path(tmp) / 'artifacts' / 'training_history.csv', encoding='utf-8') as f:
                row = list(csv.DictReader(f))[0]
            checkpoint = torch.load(Path(tmp) / 'ckpt-last.pth', weights_only=False)
            self.assertEqual(checkpoint['epoch'], start_epoch)
            scalars = {}
            for call in writer.add_scalar.call_args_list:
                tag, value, step = call.args
                scalars.setdefault(tag, []).append((step, value))
            return row, scalars, gradients

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA training loop')
    def test_resumed_schedule_gradients_and_logs(self):
        # The real checkpoint resumes at epoch 3333: steps 9999, 10000, 10001.
        row, scalars, gradients = self._run_probe('PCN', 3333)
        self.assertEqual(scalars['Loss/Batch/FineWeight'],
                         [(9999, 0.01), (10000, 0.01), (10001, 0.1)])
        for actual, expected in zip(gradients, [2.04, 2.04, 2.4]):
            self.assertAlmostEqual(actual, expected, places=5)
        self.assertEqual(float(row['coarse_loss_raw']), 2.0)
        self.assertEqual(float(row['fine_loss_raw']), 4.0)
        self.assertAlmostEqual(float(row['total_loss_raw']), 2.16, places=5)
        self.assertEqual(float(row['fine_loss_weight_start']), 0.01)
        self.assertEqual(float(row['fine_loss_weight_end']), 0.1)
        self.assertAlmostEqual(scalars['Loss/Epoch/Total'][0][1], 2160., places=3)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA training loop')
    def test_schedule_counts_optimizer_updates(self):
        # Four batches per epoch, accumulating two batches per optimizer update.
        row, scalars, gradients = self._run_probe('PCN', 5000, step_per_update=2, batch_count=4)
        self.assertEqual([value for step, value in scalars['Loss/Batch/FineWeight']],
                         [0.01, 0.01, 0.1, 0.1])
        self.assertAlmostEqual(gradients[0], 4.08, places=5)
        self.assertAlmostEqual(gradients[1], 4.8, places=5)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA training loop')
    def test_other_model_keeps_equal_weights(self):
        row, scalars, gradients = self._run_probe('FoldingNet', 0)
        self.assertNotIn('Loss/Batch/FineWeight', scalars)
        self.assertTrue(all(abs(gradient - 6.0) < 1e-5 for gradient in gradients))
        self.assertEqual(float(row['total_loss_raw']), 6.0)
        self.assertEqual(row['fine_loss_weight_start'], '')
        self.assertEqual(row['fine_loss_weight_end'], '')

    def test_history_preserves_legacy_rows_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'training_history.csv'
            path.write_text(
                'run_id,epoch,sample_count,coarse_loss_raw,fine_loss_raw,total_loss_raw,learning_rate\n'
                'old,0,1,2,4,6,0.0001\n', encoding='utf-8')
            for _ in range(2):
                record_training_history(tmp, 'new', 1, 3, 2, 4, 2.16, 0.0001, 0.01, 0.1)
            with open(path, encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['total_loss_raw'], '6')
            self.assertEqual(rows[0]['fine_loss_weight_start'], '')
            self.assertEqual(rows[1]['fine_loss_weight_end'], '0.1')


if __name__ == '__main__':
    unittest.main(verbosity=2)
