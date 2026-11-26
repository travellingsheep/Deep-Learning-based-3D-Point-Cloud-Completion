"""CPU smoke-test driver for the Student B evaluation pipeline.

Usage (run from the ``PoinTr`` directory)::

    set PYTHONPATH=<repo>\\dev\\_testdeps;<repo>\\dev\\testsupport\\stubs;.
    python ..\\dev\\testsupport\\run_smoke.py train
    python ..\\dev\\testsupport\\run_smoke.py test

The script patches torch so that the CUDA-oriented code paths (``.cuda()``,
``DataParallel``) run on the CPU, and replaces the CUDA chamfer loss of the PCN
model with a pure-torch, differentiable implementation.  The evaluation code
under test (datasets, metrics, artifacts, runner) is *not* patched.
"""

import os
import sys

# ---------------------------------------------------------------------------
# CPU compatibility patches (must happen before torch is used by the project)
# ---------------------------------------------------------------------------
import torch

torch.Tensor.cuda = lambda self, *args, **kwargs: self
torch.nn.Module.cuda = lambda self, *args, **kwargs: self
torch.cuda.synchronize = lambda *args, **kwargs: None


class _TorchChamferL2(object):
    """Differentiable squared Chamfer distance used only by the smoke test."""

    def __call__(self, prediction, gt):
        losses = []
        for batch in range(prediction.size(0)):
            pred = prediction[batch]
            target = gt[batch]
            target_to_pred = torch.cdist(target, pred) ** 2
            loss = target_to_pred.min(dim=1).values.mean()
            row_sums = 0.0
            for start in range(0, pred.size(0), 512):
                chunk = pred[start:start + 512]
                chunk_dist = torch.cdist(chunk, target) ** 2
                row_sums = row_sums + chunk_dist.min(dim=1).values.sum()
            losses.append(loss + row_sums / pred.size(0))
        return torch.stack(losses).mean()


def _install_torch_loss():
    import models.PCN as pcn_module

    def build_loss_func(self):
        self.loss_func = _TorchChamferL2()

    pcn_module.PCN.build_loss_func = build_loss_func


def _build_args(mode):
    import argparse

    rest = sys.argv[2:]
    argv = [sys.argv[0], '--config', '../dev/pcn_smoke/PCN_smoke_cpu.yaml',
            '--exp_name', 'smoke', '--num_workers', '0', '--seed', '0',
            '--val_freq', '1', '--save_freq', '0'] + rest
    if mode == 'test':
        argv += ['--test', '--ckpts', os.path.join(
            'experiments', 'PCN_smoke_cpu', 'pcn_smoke', 'smoke', 'ckpt-last.pth')]
    sys.argv = argv
    from utils import parser
    return parser.get_args()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'train'
    args = _build_args(mode)
    args.use_gpu = False
    args.distributed = False

    from utils.config import get_config
    from utils.exp_tracker import inject_eval_seeds, initialize_experiment_artifacts
    from utils.logger import get_root_logger
    from utils import misc

    logger = get_root_logger(log_file=os.path.join(args.experiment_path, 'smoke.log'),
                             name=args.log_name)
    config = get_config(args, logger=logger)
    config.dataset.train.others.bs = config.total_bs
    inject_eval_seeds(args, config)
    initialize_experiment_artifacts(args, config, search_root=os.path.dirname(os.path.abspath(__file__)))
    misc.set_random_seed(args.seed, deterministic=False)

    _install_torch_loss()

    from tools import runner
    if mode == 'test':
        runner.test_net(args, config)
    else:
        runner.run_net(args, config, train_writer=None, val_writer=None)


if __name__ == '__main__':
    main()
