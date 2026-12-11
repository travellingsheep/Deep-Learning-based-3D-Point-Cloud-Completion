#!/usr/bin/env bash
set -euo pipefail

# Run with the existing project Python environment activated.
# Optional Python flags, e.g. --render-only or --device cuda:1, are forwarded.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# PCN: cases frozen from experiments\PCN\visualization\test_pcn_vis\artifacts\test\epoch_150\cases.csv
python tools/compare_checkpoint_progress.py \
  --artifacts-dir 'experiments/PCN/visualization/test_pcn_vis/artifacts' \
  --checkpoint-dir '../../pcn-results/pcn-results/pcn_full_8522abf_20261202_012628' \
  --best-epoch 150 \
  --epochs 49 99 150 \
  --case 'success:1:02691156:d18f2aeae4146464bd46d022fd7d80aa:00' \
  --case 'success:2:02691156:a6aa2281ebfd822e9b2acbfd8323f804:00' \
  --case 'success:3:02691156:ccfe789ebc77be87e71a4f02883f26bc:00' \
  --case 'success:4:02691156:ac0234f2b9f195e3cc1281a5f11b5a5b:00' \
  --case 'success:5:02691156:a2de53a5de7ea01dd01b5600c06c528d:00' \
  --case 'failure:1:03636649:8e34bb5570f790b0796c584ff1fcf56d:00' \
  --case 'failure:2:03636649:169d73f18f7b17bb4a6ecce2eeb45768:00' \
  --case 'failure:3:04379243:495db04c204196ec47c638c0eee4a2b3:00' \
  --case 'failure:4:04256520:430d315cdf5b3ca7963845a6a5eacb6c:00' \
  --case 'failure:5:03636649:75cd24d6b485e9e01735ea0e092a805a:00' \
  "$@"

# FoldingNet: cases frozen from experiments\FoldingNet\PCN_models\test_foldingnet_best_vis\artifacts\test\epoch_146\cases.csv
python tools/compare_checkpoint_progress.py \
  --artifacts-dir 'experiments/FoldingNet/PCN_models/test_foldingnet_best_vis/artifacts' \
  --checkpoint-dir '../../foldingnet-results/foldingnet_full_8522abf_20261203_235805' \
  --best-epoch 146 \
  --epochs 49 99 146 \
  --case 'success:1:02691156:e2116e0b34db656dfca1f1143bb6bc17:00' \
  --case 'success:2:02691156:ccfe789ebc77be87e71a4f02883f26bc:00' \
  --case 'success:3:02691156:4b10780b9e0f93f1d32761b337f8b72a:00' \
  --case 'success:4:02691156:3a7e396786751f544c3a35cee92bb95b:00' \
  --case 'success:5:03636649:bd234f132e160fad8f045e3f1e9c8518:00' \
  --case 'failure:1:03636649:fcd263dc05862ad1bec3353c29751fdf:00' \
  --case 'failure:2:03636649:4aee1567027d9dd14357a62465045ec4:00' \
  --case 'failure:3:03001627:ff5a945aef7a68ffcf9ff3ee543c2925:00' \
  --case 'failure:4:02691156:b6dc4ddde769573df551b6c3f174499e:00' \
  --case 'failure:5:03001627:816d1c517ef6bf7890a9ce3e4b15521e:00' \
  "$@"

# PoinTr: cases frozen from experiments\PoinTr\PCN_models\test_pointr_best_vis\artifacts\test\epoch_298\cases.csv
python tools/compare_checkpoint_progress.py \
  --artifacts-dir 'experiments/PoinTr/PCN_models/test_pointr_best_vis/artifacts' \
  --checkpoint-dir '../../pointr-results/pointr_full_8522abf_20261203_235805' \
  --best-epoch 298 \
  --epochs 49 99 149 199 249 298 \
  --case 'success:1:03636649:bd234f132e160fad8f045e3f1e9c8518:00' \
  --case 'success:2:02691156:4b10780b9e0f93f1d32761b337f8b72a:00' \
  --case 'success:3:02691156:e777a6a46ae240a7bd46d022fd7d80aa:00' \
  --case 'success:4:02691156:ac0234f2b9f195e3cc1281a5f11b5a5b:00' \
  --case 'success:5:02691156:a6aa2281ebfd822e9b2acbfd8323f804:00' \
  --case 'failure:1:04256520:430d315cdf5b3ca7963845a6a5eacb6c:00' \
  --case 'failure:2:04256520:b15fb2ddfff73f502cf0d9a4f66100ac:00' \
  --case 'failure:3:04379243:6ace903899706a5819fb4103277a6b93:00' \
  --case 'failure:4:02933112:62d67406fb239e21533276a8c0b1c862:00' \
  --case 'failure:5:02933112:5556112e5f36cf2755f46d55537192b6:00' \
  "$@"
