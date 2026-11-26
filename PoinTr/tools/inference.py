##############################################################
# % Author: Castle
# % Date:14/01/2023
###############################################################
import argparse
import os
import numpy as np
import cv2
import sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, '../'))

from tools import builder
from utils.config import cfg_from_yaml_file
from utils import misc
from datasets.io import IO
from datasets.data_transforms import RandomSamplePoints, derive_sample_seed, ToTensor


INPUT_POINTS = 2048


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'model_config', 
        help = 'yaml config file')
    parser.add_argument(
        'model_checkpoint', 
        help = 'pretrained weight')
    parser.add_argument('--pc_root', type=str, default='', help='Pc root')
    parser.add_argument('--pc', type=str, default='', help='Pc file')   
    parser.add_argument(
        '--save_vis_img',
        action='store_true',
        default=False,
        help='whether to save img of complete point cloud') 
    parser.add_argument(
        '--out_pc_root',
        type=str,
        default='',
        help='root of the output pc file. '
        'Default not saving the visualization images.')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--seed', type=int, default=0,
        help='seed used by the deterministic 2048-point input sampling')
    args = parser.parse_args()

    assert args.save_vis_img or (args.out_pc_root != '')
    assert args.model_config is not None
    assert args.model_checkpoint is not None
    assert (args.pc != '') or (args.pc_root != '')

    return args


def _sample_input(pc_ndarray, sample_key, seed):
    """Deterministically sample / zero-pad a raw point cloud to 2048 points.

    Uses exactly the same helper as the validation / test datasets, so the
    same file always produces the same input (and the recorded indices).
    """
    sampler = RandomSamplePoints({'n_points': INPUT_POINTS, 'deterministic': True})
    rng = np.random.default_rng(derive_sample_seed(seed, 'inference', sample_key, '00'))
    return sampler.sample(pc_ndarray, rng=rng)


def inference_single(model, pc_path, args, config, root=None):
    if root is not None:
        pc_file = os.path.join(root, pc_path)
    else:
        pc_file = pc_path
    # read single point cloud
    pc_ndarray = IO.get(pc_file).astype(np.float32)

    # Sample first, then normalize, so that
    # input[i] == (loaded[indices[i]] - center) / scale holds exactly.
    sample_key = pc_path.replace('\\', '/')
    sampled, input_sample_indices, input_valid_mask = _sample_input(
        pc_ndarray, sample_key, args.seed)

    is_shapenet = config.dataset.train._base_['NAME'] == 'ShapeNet'
    if is_shapenet:
        # normalize it to fit the model on ShapeNet-55/34
        centroid = np.mean(pc_ndarray, axis=0)
        centered = pc_ndarray - centroid
        scale = np.max(np.sqrt(np.sum(centered ** 2, axis=1)))
        sampled = (sampled - centroid) / scale
        sampled[~input_valid_mask] = 0.0

    input_tensor = ToTensor(None)(sampled).unsqueeze(0).to(args.device.lower())
    # inference
    ret = model(input_tensor)
    coarse_points = ret[0].squeeze(0).detach().cpu().numpy()
    dense_points = ret[-1].squeeze(0).detach().cpu().numpy()

    if is_shapenet:
        # denormalize it to adapt for the original input
        dense_points = dense_points * scale
        dense_points = dense_points + centroid

    target_root = args.out_pc_root if args.out_pc_root != '' else os.path.dirname(os.path.abspath(pc_file))
    if root is not None:
        rel_path = os.path.splitext(pc_path)[0]
    else:
        rel_path = os.path.splitext(os.path.basename(pc_path))[0]
    target_path = os.path.join(target_root, rel_path)
    os.makedirs(target_path, exist_ok=True)

    np.save(os.path.join(target_path, 'fine.npy'), dense_points)
    np.savez_compressed(
        os.path.join(target_path, 'sample.npz'),
        input=sampled.astype(np.float32),
        coarse=coarse_points.astype(np.float32),
        prediction=dense_points.astype(np.float32),
        input_sample_indices=input_sample_indices.astype(np.int64),
        input_valid_mask=input_valid_mask.astype(bool),
    )
    if args.save_vis_img:
        input_img = misc.get_ptcloud_img(sampled)
        dense_img = misc.get_ptcloud_img(dense_points)
        cv2.imwrite(os.path.join(target_path, 'input.jpg'), input_img)
        cv2.imwrite(os.path.join(target_path, 'fine.jpg'), dense_img)

    return target_path


def main():
    args = get_args()

    # init config
    config = cfg_from_yaml_file(args.model_config)
    # build model
    base_model = builder.model_builder(config.model)
    builder.load_model(base_model, args.model_checkpoint)

    import torch
    device = args.device.lower()
    if device.startswith('cuda') and not torch.cuda.is_available():
        device = 'cpu'
        print('CUDA is not available, running inference on CPU.')
    args.device = device
    base_model.to(device)
    base_model.eval()

    if args.pc_root != '':
        pc_file_list = os.listdir(args.pc_root)
        for pc_file in pc_file_list:
            inference_single(base_model, pc_file, args, config, root=args.pc_root)
    else:
        inference_single(base_model, args.pc, args, config)

if __name__ == '__main__':
    main()
