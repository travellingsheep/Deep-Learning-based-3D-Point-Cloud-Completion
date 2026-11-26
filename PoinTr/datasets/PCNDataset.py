import torch.utils.data as data
import numpy as np
import os, sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
import data_transforms
from .io import IO
import random
import os
import json
from .build import DATASETS
from utils.logger import *


# References:
# - https://github.com/hzxie/GRNet/blob/master/utils/data_loaders.py

INPUT_POINTS = 2048


class PCNBase(data.Dataset):
    """Shared implementation of the PCN / PCNv2 completion datasets.

    Besides the legacy ``(partial, gt)`` pair the dataset now also emits the
    sampling metadata required by the evaluation artifacts:

    ``meta = {
        'view_id': '00',
        'input_sample_indices': int64(2048,),  # -1 marks a zero padding row
        'input_valid_mask': bool(2048,),       # identical to indices >= 0
    }``

    Validation / test sampling is deterministic: it is seeded from
    (seed, taxonomy_id, model_id, view_id) so the same checkpoint always sees
    exactly the same input points. Training keeps the original random
    sampling and random mirror augmentation.
    """

    # def __init__(self, data_root, subset, class_choice = None):
    def __init__(self, config):
        self.partial_points_path = config.PARTIAL_POINTS_PATH
        self.complete_points_path = config.COMPLETE_POINTS_PATH
        self.category_file = config.CATEGORY_FILE_PATH
        self.npoints = config.N_POINTS
        self.subset = config.subset
        self.cars = config.CARS
        self.seed = getattr(config, 'seed', 0)
        if self.seed is None:
            self.seed = 0
        self.seed = int(self.seed)

        # Load the dataset indexing file
        self.dataset_categories = []
        with open(self.category_file) as f:
            self.dataset_categories = json.loads(f.read())
            if config.CARS:
                self.dataset_categories = [dc for dc in self.dataset_categories if dc['taxonomy_id'] == '02958343']

        self.n_renderings = 8 if self.subset == 'train' else 1
        self.file_list = self._get_file_list(self.subset, self.n_renderings)
        self.sampler = data_transforms.RandomSamplePoints({
            'n_points': INPUT_POINTS,
            'deterministic': self.subset != 'train',
        })
        self.transforms = self._get_transforms(self.subset)

    def _get_transforms(self, subset):
        # Sampling is handled explicitly in __getitem__ so that the chosen
        # indices can be recorded; only the remaining augmentations live here.
        if subset == 'train':
            return data_transforms.Compose([{
                'callback': 'RandomMirrorPoints',
                'objects': ['partial', 'gt']
            }, {
                'callback': 'ToTensor',
                'objects': ['partial', 'gt']
            }])
        return data_transforms.Compose([{
            'callback': 'ToTensor',
            'objects': ['partial', 'gt']
        }])

    def _get_file_list(self, subset, n_renderings=1):
        """Prepare file list for the dataset"""
        file_list = []

        for dc in self.dataset_categories:
            print_log('Collecting files of Taxonomy [ID=%s, Name=%s]' % (dc['taxonomy_id'], dc['taxonomy_name']), logger='PCNDATASET')
            samples = dc[subset]

            for s in samples:
                file_list.append({
                    'taxonomy_id':
                    dc['taxonomy_id'],
                    'model_id':
                    s,
                    'partial_path': [
                        self.partial_points_path % (subset, dc['taxonomy_id'], s, i)
                        for i in range(n_renderings)
                    ],
                    'gt_path':
                    self.complete_points_path % (subset, dc['taxonomy_id'], s),
                })

        print_log('Complete collecting files of the dataset. Total files: %d' % len(file_list), logger='PCNDATASET')
        return file_list

    def _get_sample_rng(self, taxonomy_id, model_id, view_id):
        if not self.sampler.deterministic:
            return None
        seed = data_transforms.derive_sample_seed(self.seed, taxonomy_id, model_id, view_id)
        return np.random.default_rng(seed)

    def _prepare_sample(self, sample):
        rand_idx = random.randint(0, self.n_renderings - 1) if self.subset == 'train' else 0
        view_id = '%02d' % rand_idx
        taxonomy_id = sample['taxonomy_id']
        model_id = sample['model_id']

        partial_path = sample['partial_path']
        if type(partial_path) == list:
            partial_path = partial_path[rand_idx]
        partial = IO.get(partial_path).astype(np.float32)
        gt = IO.get(sample['gt_path']).astype(np.float32)

        assert gt.shape[0] == self.npoints

        rng = self._get_sample_rng(taxonomy_id, model_id, view_id)
        partial, input_sample_indices, input_valid_mask = self.sampler.sample(partial, rng=rng)

        data = {'partial': partial, 'gt': gt}
        if self.transforms is not None:
            data = self.transforms(data)

        meta = {
            'view_id': view_id,
            'input_sample_indices': input_sample_indices,
            'input_valid_mask': input_valid_mask,
        }
        return data['partial'], data['gt'], meta

    def __getitem__(self, idx):
        sample = self.file_list[idx]
        partial, gt, meta = self._prepare_sample(sample)
        return sample['taxonomy_id'], sample['model_id'], (partial, gt, meta)

    def __len__(self):
        return len(self.file_list)


@DATASETS.register_module()
class PCN(PCNBase):
    pass


@DATASETS.register_module()
class PCNv2(PCNBase):
    pass
