"""CPU smoke-test driver for the AdaPoinTr baseline (Student B scaffold).

Usage (run from the ``PoinTr`` directory)::

    set PYTHONPATH=<repo>\\dev\\_testdeps;<repo>\\dev\\testsupport\\stubs;.
    python ..\\dev\\testsupport\\run_adapointr_smoke.py train
    python ..\\dev\\testsupport\\run_adapointr_smoke.py test

Unlike ``run_smoke.py`` (PCN), AdaPoinTr's own ``get_loss`` is kept: the FPS
sampling / graph attention need the ``pointnet2_ops`` shim and the training loss
needs ``chamfer.backward``, both implemented in pure PyTorch under
``dev/testsupport/stubs``.  The model is a tiny AdaPoinTr (32 queries, 1024
points) trained on the shared synthetic PCN data so the whole
train -> validate -> test -> artifacts pipeline runs on a CPU-only machine.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
POINTR_DIR = REPO_ROOT / 'PoinTr'
# ``python ..\dev\testsupport\run_adapointr_smoke.py`` puts dev/testsupport (not
# PoinTr) on sys.path, so add the project sources explicitly.
if str(POINTR_DIR) not in sys.path:
    sys.path.insert(0, str(POINTR_DIR))

# ---------------------------------------------------------------------------
# CPU compatibility patches (must happen before torch is used by the project)
# ---------------------------------------------------------------------------
import torch

torch.Tensor.cuda = lambda self, *args, **kwargs: self
torch.nn.Module.cuda = lambda self, *args, **kwargs: self
torch.cuda.synchronize = lambda *args, **kwargs: None


def _build_args(mode):
    import argparse

    rest = sys.argv[2:]
    argv = [sys.argv[0],
            '--config', '../dev/adapointr_smoke/AdaPoinTr_smoke_cpu.yaml',
            '--exp_name', 'adapointr_smoke', '--num_workers', '0', '--seed', '0',
            '--val_freq', '1', '--save_freq', '0'] + rest
    if mode == 'test':
        argv += ['--test', '--ckpts', os.path.join(
            'experiments', 'AdaPoinTr_smoke_cpu', 'adapointr_smoke',
            'adapointr_smoke', 'ckpt-last.pth')]
    sys.argv = argv
    from utils import parser
    return parser.get_args()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'train'
    if mode not in ('train', 'test'):
        raise SystemExit('usage: run_adapointr_smoke.py [train|test]')
    args = _build_args(mode)
    args.use_gpu = False
    args.distributed = False

    from utils.config import get_config
    from utils.exp_tracker import inject_eval_seeds, initialize_experiment_artifacts
    from utils.logger import get_root_logger
    from utils import misc

    logger = get_root_logger(
        log_file=os.path.join(args.experiment_path, 'adapointr_smoke.log'),
        name=args.log_name)
    config = get_config(args, logger=logger)
    config.dataset.train.others.bs = config.total_bs
    inject_eval_seeds(args, config)
    initialize_experiment_artifacts(
        args, config, search_root=os.path.dirname(os.path.abspath(__file__)))
    misc.set_random_seed(args.seed, deterministic=False)

    from tools import runner
    if mode == 'test':
        runner.test_net(args, config)
    else:
        runner.run_net(args, config, train_writer=None, val_writer=None)


if __name__ == '__main__':
    main()
