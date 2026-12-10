import torch
import torch.nn as nn
import numpy as np
import os
import json
from tools import builder
from utils import misc, dist_utils, eval_artifacts
import time
from utils.logger import *
from utils.AverageMeter import AverageMeter
from utils.exp_tracker import ModelConfigRegistry, record_training_history
from utils.metrics import Metrics, ChamferDistanceL1, ChamferDistanceL2, compute_sample_metrics

def run_net(args, config, train_writer=None, val_writer=None):
    logger = get_logger(args.log_name)
    # build dataset
    (train_sampler, train_dataloader), (_, test_dataloader) = builder.dataset_builder(args, config.dataset.train), \
                                                            builder.dataset_builder(args, config.dataset.val)
    # build model
    base_model = builder.model_builder(config.model)
    if args.use_gpu:
        base_model.to(args.local_rank)

    # from IPython import embed; embed()
    
    # parameter setting
    start_epoch = 0
    best_metrics = None
    metrics = None

    # resume ckpts
    if args.resume:
        start_epoch, best_metrics = builder.resume_model(base_model, args, logger = logger)
        best_metrics = Metrics(config.consider_metric, best_metrics)
    elif args.start_ckpts is not None:
        builder.load_model(base_model, args.start_ckpts, logger = logger)

    # print model info
    print_log('Trainable_parameters:', logger = logger)
    print_log('=' * 25, logger = logger)
    for name, param in base_model.named_parameters():
        if param.requires_grad:
            print_log(name, logger=logger)
    print_log('=' * 25, logger = logger)
    
    print_log('Untrainable_parameters:', logger = logger)
    print_log('=' * 25, logger = logger)
    for name, param in base_model.named_parameters():
        if not param.requires_grad:
            print_log(name, logger=logger)
    print_log('=' * 25, logger = logger)

    # DDP
    if args.distributed:
        # Sync BN
        if args.sync_bn:
            base_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(base_model)
            print_log('Using Synchronized BatchNorm ...', logger = logger)
        base_model = nn.parallel.DistributedDataParallel(base_model, device_ids=[args.local_rank % torch.cuda.device_count()], find_unused_parameters=True)
        print_log('Using Distributed Data parallel ...' , logger = logger)
    else:
        print_log('Using Data parallel ...' , logger = logger)
        base_model = nn.DataParallel(base_model).cuda()
    # optimizer & scheduler
    optimizer = builder.build_optimizer(base_model, config)
    
    # Criterion
    ChamferDisL1 = ChamferDistanceL1()
    ChamferDisL2 = ChamferDistanceL2()


    if args.resume:
        builder.resume_optimizer(optimizer, args, logger = logger)
    scheduler = builder.build_scheduler(base_model, optimizer, config, last_epoch=start_epoch-1)

    artifacts_dir = os.path.join(args.experiment_path, 'artifacts')
    model_registry = None
    if getattr(args, 'local_rank', 0) == 0:
        model_registry = ModelConfigRegistry(
            artifacts_dir=artifacts_dir,
            run_id=args.exp_name,
            model_config=config.model,
        )

    # trainval
    # training
    is_pcn = config.model.NAME == 'PCN'
    n_batches = len(train_dataloader)
    # Checkpoints are saved at epoch boundaries; resume with the same loader/batch config.
    global_step = start_epoch * (n_batches // config.step_per_update)
    base_model.zero_grad()
    for epoch in range(start_epoch, config.max_epoch + 1):
        if args.distributed:
            train_sampler.set_epoch(epoch)
        base_model.train()

        epoch_start_time = time.time()
        batch_start_time = time.time()
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter(['SparseLoss', 'DenseLoss'])
        epoch_lr = float(optimizer.param_groups[0]['lr'])
        epoch_sample_count = 0
        epoch_sparse_loss_sum = 0.0
        epoch_dense_loss_sum = 0.0
        epoch_total_loss_sum = 0.0
        fine_loss_weight_start = None
        fine_loss_weight_end = None

        num_iter = 0

        base_model.train()  # set model to training mode
        for idx, (taxonomy_ids, model_ids, data) in enumerate(train_dataloader):
            data_time.update(time.time() - batch_start_time)
            npoints = config.dataset.train._base_.N_POINTS
            dataset_name = config.dataset.train._base_.NAME
            if dataset_name == 'PCN' or dataset_name == 'Completion3D' or dataset_name == 'Projected_ShapeNet':
                partial = data[0].cuda()
                gt = data[1].cuda()
                if config.dataset.train._base_.CARS:
                    if idx == 0:
                        print_log('padding while KITTI training', logger=logger)
                    partial = misc.random_dropping(partial, epoch) # specially for KITTI finetune

            elif dataset_name == 'ShapeNet':
                gt = data.cuda()
                partial, _ = misc.seprate_point_cloud(gt, npoints, [int(npoints * 1/4) , int(npoints * 3/4)], fixed_points = None)
                partial = partial.cuda()
            else:
                raise NotImplementedError(f'Train phase do not support {dataset_name}')

            num_iter += 1
           
            ret = base_model(partial)
            
            sparse_loss, dense_loss = base_model.module.get_loss(ret, gt, epoch)

            fine_loss_weight = base_model.module.get_loss_weight(global_step) if is_pcn else 1.0
            if is_pcn:
                if fine_loss_weight_start is None:
                    fine_loss_weight_start = fine_loss_weight
                fine_loss_weight_end = fine_loss_weight
            _loss = sparse_loss + fine_loss_weight * dense_loss
            _loss.backward()

            # forward
            if num_iter == config.step_per_update:
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), getattr(config, 'grad_norm_clip', 10), norm_type=2)
                num_iter = 0
                optimizer.step()
                global_step += 1
                base_model.zero_grad()

            if args.distributed:
                sparse_loss = dist_utils.reduce_tensor(sparse_loss, args)
                dense_loss = dist_utils.reduce_tensor(dense_loss, args)
                losses.update([sparse_loss.item() * 1000, dense_loss.item() * 1000])
            else:
                losses.update([sparse_loss.item() * 1000, dense_loss.item() * 1000])

            batch_samples = int(partial.size(0)) * (int(getattr(args, 'world_size', 1)) if args.distributed else 1)
            sparse_raw = float(sparse_loss.item())
            dense_raw = float(dense_loss.item())
            total_raw = sparse_raw + fine_loss_weight * dense_raw
            epoch_sample_count += batch_samples
            epoch_sparse_loss_sum += sparse_raw * batch_samples
            epoch_dense_loss_sum += dense_raw * batch_samples
            epoch_total_loss_sum += total_raw * batch_samples

            if args.distributed:
                torch.cuda.synchronize()

            n_itr = epoch * n_batches + idx
            if train_writer is not None:
                train_writer.add_scalar('Loss/Batch/Sparse', sparse_raw * 1000, n_itr)
                train_writer.add_scalar('Loss/Batch/Dense', dense_raw * 1000, n_itr)
                train_writer.add_scalar('Loss/Batch/Total', total_raw * 1000, n_itr)
                if is_pcn:
                    train_writer.add_scalar('Loss/Batch/FineWeight', fine_loss_weight, n_itr)

            batch_time.update(time.time() - batch_start_time)
            batch_start_time = time.time()

            if idx % 100 == 0:
                print_log('[Epoch %d/%d][Batch %d/%d] BatchTime = %.3f (s) DataTime = %.3f (s) Losses = %s lr = %.6f' %
                            (epoch, config.max_epoch, idx + 1, n_batches, batch_time.val(), data_time.val(),
                            ['%.4f' % l for l in losses.val()], optimizer.param_groups[0]['lr']) +
                            (f' Total = {total_raw * 1000:.4f} alpha = {fine_loss_weight:g}' if is_pcn else ''), logger = logger)

            if config.scheduler.type == 'GradualWarmup':
                if n_itr < config.scheduler.kwargs_2.total_epoch:
                    scheduler.step()

        if isinstance(scheduler, list):
            for item in scheduler:
                item.step()
        else:
            scheduler.step()
        epoch_end_time = time.time()

        coarse_loss_raw = epoch_sparse_loss_sum / epoch_sample_count if epoch_sample_count > 0 else 0.0
        fine_loss_raw = epoch_dense_loss_sum / epoch_sample_count if epoch_sample_count > 0 else 0.0
        total_loss_raw = epoch_total_loss_sum / epoch_sample_count if epoch_sample_count > 0 else 0.0

        if train_writer is not None:
            train_writer.add_scalar('Loss/Epoch/Sparse', losses.avg(0), epoch)
            train_writer.add_scalar('Loss/Epoch/Dense', losses.avg(1), epoch)
            train_writer.add_scalar('Loss/Epoch/Total', total_loss_raw * 1000, epoch)
            train_writer.add_scalar('LR/Epoch', epoch_lr, epoch)
            if is_pcn:
                train_writer.add_scalar('Loss/Epoch/FineWeightStart', fine_loss_weight_start, epoch)
                train_writer.add_scalar('Loss/Epoch/FineWeightEnd', fine_loss_weight_end, epoch)
        if getattr(args, 'local_rank', 0) == 0:
            record_training_history(
                artifacts_dir=artifacts_dir,
                run_id=args.exp_name,
                epoch=epoch,
                sample_count=epoch_sample_count,
                coarse_loss_raw=coarse_loss_raw,
                fine_loss_raw=fine_loss_raw,
                total_loss_raw=total_loss_raw,
                learning_rate=epoch_lr,
                fine_loss_weight_start=fine_loss_weight_start,
                fine_loss_weight_end=fine_loss_weight_end,
            )
        print_log('[Training] EPOCH: %d EpochTime = %.3f (s) Losses = %s' %
            (epoch,  epoch_end_time - epoch_start_time, ['%.4f' % l for l in losses.avg()]), logger = logger)

        if epoch % args.val_freq == 0:
            # Validate the current model
            metrics = validate(base_model, test_dataloader, epoch, ChamferDisL1, ChamferDisL2, val_writer, args, config, logger=logger)

            # Save ckeckpoints
            if  metrics.better_than(best_metrics):
                best_metrics = metrics
                builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, 'ckpt-best', args, logger = logger)
                if model_registry is not None:
                    model_registry.register_checkpoint('../ckpt-best.pth', epoch, role='best')
        builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, 'ckpt-last', args, logger = logger)
        if model_registry is not None:
            model_registry.register_checkpoint('../ckpt-last.pth', epoch, role='last')
        save_freq = int(getattr(args, 'save_freq', 0))
        should_save_periodic = save_freq > 0 and ((epoch + 1) % save_freq == 0)
        should_save_final = (config.max_epoch - epoch) < 2
        if should_save_periodic or should_save_final:
            ckpt_prefix = f'ckpt-epoch-{epoch:03d}'
            builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, ckpt_prefix, args, logger = logger)
            if model_registry is not None:
                model_registry.register_checkpoint(f'../{ckpt_prefix}.pth', epoch, role='epoch')
    if train_writer is not None and val_writer is not None:
        train_writer.close()
        val_writer.close()


def _load_checkpoint_epoch(ckpt_path):
    """Read the epoch stored inside a checkpoint without loading the model."""
    try:
        try:
            checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        except TypeError:  # older torch versions do not accept weights_only
            checkpoint = torch.load(ckpt_path, map_location='cpu')
        epoch = checkpoint.get('epoch', 0) if isinstance(checkpoint, dict) else 0
        return max(0, int(epoch))
    except Exception:
        return 0


def _extract_meta(data):
    """Return the sampling metadata dict emitted by PCN/PCNv2, if present."""
    if isinstance(data, (list, tuple)) and len(data) >= 3 and isinstance(data[2], dict):
        return data[2]
    return None


def _meta_item(meta, key, default=None):
    if meta is None or key not in meta:
        return default
    value = meta[key]
    if torch.is_tensor(value):
        if value.dim() == 0:
            return value.item()
        return value[0]
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return value


def _taxonomy_id(taxonomy_ids):
    value = taxonomy_ids[0]
    return value if isinstance(value, str) else value.item()


def _model_id(model_ids):
    value = model_ids[0]
    return value if isinstance(value, str) else value.item()


def _to_float(value):
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(value)


def _write_epoch_artifacts(artifacts_root, run_id, split, epoch, rows):
    eval_artifacts.write_epoch_metric_conventions(artifacts_root, split, epoch)
    if not rows:
        return
    eval_artifacts.write_sample_metrics_csv(artifacts_root, split, epoch, rows)
    eval_artifacts.write_metric_summary_csv(artifacts_root, split, epoch, rows, run_id=run_id)


def _sample_npz_arrays(partial, coarse_points, dense_points, gt, meta):
    input_sample_indices = _meta_item(meta, 'input_sample_indices')
    input_valid_mask = _meta_item(meta, 'input_valid_mask')
    arrays = {
        'input': eval_artifacts.to_numpy(partial[0]).astype(np.float32),
        'coarse': eval_artifacts.to_numpy(coarse_points[0]).astype(np.float32),
        'prediction': eval_artifacts.to_numpy(dense_points[0]).astype(np.float32),
        'gt': eval_artifacts.to_numpy(gt[0]).astype(np.float32),
        'input_sample_indices': eval_artifacts.to_numpy(input_sample_indices).astype(np.int64),
        'input_valid_mask': eval_artifacts.to_numpy(input_valid_mask).astype(bool),
    }
    return arrays


def validate(base_model, test_dataloader, epoch, ChamferDisL1, ChamferDisL2, val_writer, args, config, logger = None):
    print_log(f"[VALIDATION] Start validating epoch {epoch}", logger = logger)
    base_model.eval()  # set model to eval mode

    test_losses = AverageMeter(['SparseLossL1', 'SparseLossL2', 'DenseLossL1', 'DenseLossL2'])
    test_metrics = AverageMeter(Metrics.names())
    category_metrics = dict()
    n_samples = len(test_dataloader) # bs is 1

    interval = max(1, n_samples // 10)

    export_artifacts = int(getattr(args, 'local_rank', 0)) == 0
    artifacts_root = eval_artifacts.artifacts_dir(args) if export_artifacts else None
    save_val_pc = bool(getattr(args, 'save_val_pc', False))
    rows = []

    with torch.no_grad():
        for idx, (taxonomy_ids, model_ids, data) in enumerate(test_dataloader):
            taxonomy_id = _taxonomy_id(taxonomy_ids)
            model_id = _model_id(model_ids)
            meta = _extract_meta(data)
            view_id = _meta_item(meta, 'view_id', '00')
            view_id = view_id if isinstance(view_id, str) else str(view_id)

            npoints = config.dataset.val._base_.N_POINTS
            dataset_name = config.dataset.val._base_.NAME
            if dataset_name == 'PCN' or dataset_name == 'Completion3D' or dataset_name == 'Projected_ShapeNet':
                partial = data[0].cuda() if args.use_gpu else data[0]
                gt = data[1].cuda() if args.use_gpu else data[1]
            elif dataset_name == 'ShapeNet':
                gt = data.cuda() if args.use_gpu else data
                partial, _ = misc.seprate_point_cloud(gt, npoints, [int(npoints * 1/4) , int(npoints * 3/4)], fixed_points = None)
                partial = partial.cuda() if args.use_gpu else partial
            else:
                raise NotImplementedError(f'Train phase do not support {dataset_name}')

            ret = base_model(partial)
            coarse_points = ret[0]
            dense_points = ret[-1]

            sample_metrics = compute_sample_metrics(dense_points, gt)
            _metrics = [
                sample_metrics['fscore'],
                sample_metrics['cd_l1_raw'] * 1000.0,
                sample_metrics['cd_l2_raw'] * 1000.0,
                0.0,
            ]

            sparse_loss_l1 = ChamferDisL1(coarse_points, gt)
            sparse_loss_l2 = ChamferDisL2(coarse_points, gt)
            dense_loss_l1 = torch.tensor(sample_metrics['cd_l1_raw'], device=gt.device)
            dense_loss_l2 = torch.tensor(sample_metrics['cd_l2_raw'], device=gt.device)

            if args.distributed:
                sparse_loss_l1 = _to_float(dist_utils.reduce_tensor(sparse_loss_l1, args))
                sparse_loss_l2 = _to_float(dist_utils.reduce_tensor(sparse_loss_l2, args))
                dense_loss_l1 = _to_float(dist_utils.reduce_tensor(dense_loss_l1, args))
                dense_loss_l2 = _to_float(dist_utils.reduce_tensor(dense_loss_l2, args))
                _metrics = [_to_float(dist_utils.reduce_tensor(torch.tensor(_metric, device=gt.device), args)) for _metric in _metrics]
            else:
                sparse_loss_l1 = _to_float(sparse_loss_l1)
                sparse_loss_l2 = _to_float(sparse_loss_l2)
                dense_loss_l1 = _to_float(dense_loss_l1)
                dense_loss_l2 = _to_float(dense_loss_l2)

            test_losses.update([sparse_loss_l1 * 1000, sparse_loss_l2 * 1000, dense_loss_l1 * 1000, dense_loss_l2 * 1000])

            for _tax in taxonomy_ids:
                if _tax not in category_metrics:
                    category_metrics[_tax] = AverageMeter(Metrics.names())
                category_metrics[_tax].update(_metrics)

            if export_artifacts and meta is not None:
                input_valid_mask = _meta_item(meta, 'input_valid_mask')
                input_count = int(input_valid_mask.sum().item()) if input_valid_mask is not None else int(partial.size(1))
                pointcloud_path = ''
                if save_val_pc:
                    arrays = _sample_npz_arrays(partial, coarse_points, dense_points, gt, meta)
                    pointcloud_path = eval_artifacts.save_sample_npz(
                        artifacts_root, 'val', epoch, taxonomy_id, model_id, view_id, arrays)
                row = eval_artifacts.build_sample_row(
                    run_id=args.exp_name,
                    split='val',
                    epoch=epoch,
                    taxonomy_id=taxonomy_id,
                    model_id=model_id,
                    view_id=view_id,
                    checkpoint_path='',
                    input_count=input_count,
                    prediction_count=int(dense_points.size(1)),
                    gt_count=int(gt.size(1)),
                    metrics=sample_metrics,
                    pointcloud_path=pointcloud_path,
                )
                rows.append(row)

            if (idx+1) % interval == 0:
                print_log('Val[%d/%d] Taxonomy = %s Sample = %s Losses = %s Metrics = %s' %
                            (idx + 1, n_samples, taxonomy_id, model_id, ['%.4f' % l for l in test_losses.val()], 
                            ['%.4f' % m for m in _metrics]), logger=logger)
        for _,v in category_metrics.items():
            test_metrics.update(v.avg())
        print_log('[Validation] EPOCH: %d  Metrics = %s' % (epoch, ['%.4f' % m for m in test_metrics.avg()]), logger=logger)

        if args.distributed:
            torch.cuda.synchronize()

    if export_artifacts:
        _write_epoch_artifacts(artifacts_root, args.exp_name, 'val', epoch, rows)

    # Print testing results
    try:
        shapenet_dict = json.load(open('./data/shapenet_synset_dict.json', 'r'))
    except (FileNotFoundError, json.JSONDecodeError):
        shapenet_dict = {}
    print_log('============================ VAL RESULTS ============================',logger=logger)
    msg = ''
    msg += 'Taxonomy\t'
    msg += '#Sample\t'
    for metric in test_metrics.items:
        msg += metric + '\t'
    msg += '#ModelName\t'
    print_log(msg, logger=logger)

    for taxonomy_id in category_metrics:
        msg = ''
        msg += (taxonomy_id + '\t')
        msg += (str(category_metrics[taxonomy_id].count(0)) + '\t')
        for value in category_metrics[taxonomy_id].avg():
            msg += '%.3f \t' % value
        msg += shapenet_dict.get(taxonomy_id, taxonomy_id) + '\t'
        print_log(msg, logger=logger)

    msg = ''
    msg += 'Overall\t\t'
    for value in test_metrics.avg():
        msg += '%.3f \t' % value
    print_log(msg, logger=logger)

    # Add testing results to TensorBoard; EMD is not evaluated during
    # validation, so no placeholder curve is written for it.
    if val_writer is not None:
        val_writer.add_scalar('Loss/Epoch/Sparse', test_losses.avg(0), epoch)
        val_writer.add_scalar('Loss/Epoch/Dense', test_losses.avg(2), epoch)
        for i, metric in enumerate(test_metrics.items):
            if metric == 'EMDistance':
                continue
            val_writer.add_scalar('Metric/%s' % metric, test_metrics.avg(i), epoch)

    return Metrics(config.consider_metric, test_metrics.avg())


crop_ratio = {
    'easy': 1/4,
    'median' :1/2,
    'hard':3/4
}

def test_net(args, config):
    logger = get_logger(args.log_name)
    print_log('Tester start ... ', logger = logger)
    _, test_dataloader = builder.dataset_builder(args, config.dataset.test)
 
    base_model = builder.model_builder(config.model)
    # load checkpoints
    epoch = _load_checkpoint_epoch(args.ckpts)
    checkpoint_rel = ''
    if int(getattr(args, 'local_rank', 0)) == 0:
        artifacts_root = eval_artifacts.artifacts_dir(args)
        model_registry = ModelConfigRegistry(
            artifacts_dir=artifacts_root,
            run_id=args.exp_name,
            model_config=config.model,
        )
        checkpoint_rel = model_registry.archive_checkpoint(args.ckpts, epoch=epoch, role='epoch')
    print_log('Testing checkpoint %s (epoch %d)' % (args.ckpts, epoch), logger=logger)
    builder.load_model(base_model, args.ckpts, logger = logger)
    if args.use_gpu:
        base_model.to(args.local_rank)

    #  DDP    
    if args.distributed:
        raise NotImplementedError()

    # Criterion
    ChamferDisL1 = ChamferDistanceL1()
    ChamferDisL2 = ChamferDistanceL2()

    test(base_model, test_dataloader, ChamferDisL1, ChamferDisL2, args, config, logger=logger,
         epoch=epoch, checkpoint_rel=checkpoint_rel)

def test(base_model, test_dataloader, ChamferDisL1, ChamferDisL2, args, config, logger = None,
         epoch = None, checkpoint_rel = ''):
    base_model.eval()  # set model to eval mode

    if epoch is None:
        epoch = _load_checkpoint_epoch(args.ckpts)
    if not checkpoint_rel:
        checkpoint_rel = 'checkpoints/epoch_%03d.pth' % epoch

    test_losses = AverageMeter(['SparseLossL1', 'SparseLossL2', 'DenseLossL1', 'DenseLossL2'])
    test_metrics = AverageMeter(Metrics.names())
    category_metrics = dict()
    n_samples = len(test_dataloader) # bs is 1

    export_artifacts = int(getattr(args, 'local_rank', 0)) == 0
    artifacts_root = eval_artifacts.artifacts_dir(args) if export_artifacts else None
    rows = []
    emd_available = True

    with torch.no_grad():
        for idx, (taxonomy_ids, model_ids, data) in enumerate(test_dataloader):
            taxonomy_id = _taxonomy_id(taxonomy_ids)
            model_id = _model_id(model_ids)
            meta = _extract_meta(data)
            view_id = _meta_item(meta, 'view_id', '00')
            view_id = view_id if isinstance(view_id, str) else str(view_id)

            npoints = config.dataset.test._base_.N_POINTS
            dataset_name = config.dataset.test._base_.NAME
            if dataset_name == 'PCN' or dataset_name == 'Projected_ShapeNet':
                partial = data[0].cuda() if args.use_gpu else data[0]
                gt = data[1].cuda() if args.use_gpu else data[1]

                ret = base_model(partial)
                coarse_points = ret[0]
                dense_points = ret[-1]

                if emd_available:
                    try:
                        sample_metrics = compute_sample_metrics(dense_points, gt, require_emd=True)
                    except RuntimeError as exc:
                        emd_available = False
                        print_log('EMD is unavailable, emd_raw will stay empty: %s' % exc, logger=logger)
                        sample_metrics = compute_sample_metrics(dense_points, gt)
                else:
                    sample_metrics = compute_sample_metrics(dense_points, gt)

                sparse_loss_l1 = _to_float(ChamferDisL1(coarse_points, gt))
                sparse_loss_l2 = _to_float(ChamferDisL2(coarse_points, gt))
                dense_loss_l1 = sample_metrics['cd_l1_raw']
                dense_loss_l2 = sample_metrics['cd_l2_raw']
                test_losses.update([sparse_loss_l1 * 1000, sparse_loss_l2 * 1000, dense_loss_l1 * 1000, dense_loss_l2 * 1000])

                _metrics = [
                    sample_metrics['fscore'],
                    sample_metrics['cd_l1_raw'] * 1000.0,
                    sample_metrics['cd_l2_raw'] * 1000.0,
                    sample_metrics.get('emd_raw', 0.0) * 1000.0,
                ]

                if taxonomy_id not in category_metrics:
                    category_metrics[taxonomy_id] = AverageMeter(Metrics.names())
                category_metrics[taxonomy_id].update(_metrics)

                if export_artifacts and meta is not None:
                    arrays = _sample_npz_arrays(partial, coarse_points, dense_points, gt, meta)
                    pointcloud_path = eval_artifacts.save_sample_npz(
                        artifacts_root, 'test', epoch, taxonomy_id, model_id, view_id, arrays)
                    input_valid_mask = _meta_item(meta, 'input_valid_mask')
                    input_count = int(input_valid_mask.sum().item()) if input_valid_mask is not None else int(partial.size(1))
                    row = eval_artifacts.build_sample_row(
                        run_id=args.exp_name,
                        split='test',
                        epoch=epoch,
                        taxonomy_id=taxonomy_id,
                        model_id=model_id,
                        view_id=view_id,
                        checkpoint_path=checkpoint_rel,
                        input_count=input_count,
                        prediction_count=int(dense_points.size(1)),
                        gt_count=int(gt.size(1)),
                        metrics=sample_metrics,
                        pointcloud_path=pointcloud_path,
                    )
                    rows.append(row)

            elif dataset_name == 'ShapeNet':
                gt = data.cuda() if args.use_gpu else data
                choice = [torch.Tensor([1,1,1]),torch.Tensor([1,1,-1]),torch.Tensor([1,-1,1]),torch.Tensor([-1,1,1]),
                            torch.Tensor([-1,-1,1]),torch.Tensor([-1,1,-1]), torch.Tensor([1,-1,-1]),torch.Tensor([-1,-1,-1])]
                num_crop = int(npoints * crop_ratio[args.mode])
                for item in choice:           
                    partial, _ = misc.seprate_point_cloud(gt, npoints, num_crop, fixed_points = item)
                    # NOTE: subsample the input
                    partial = misc.fps(partial, 2048)
                    ret = base_model(partial)
                    coarse_points = ret[0]
                    dense_points = ret[-1]

                    sample_metrics = compute_sample_metrics(dense_points, gt)
                    test_losses.update([
                        _to_float(ChamferDisL1(coarse_points, gt)) * 1000,
                        _to_float(ChamferDisL2(coarse_points, gt)) * 1000,
                        sample_metrics['cd_l1_raw'] * 1000,
                        sample_metrics['cd_l2_raw'] * 1000,
                    ])
                    _metrics = [
                        sample_metrics['fscore'],
                        sample_metrics['cd_l1_raw'] * 1000.0,
                        sample_metrics['cd_l2_raw'] * 1000.0,
                        0.0,
                    ]

                    if taxonomy_id not in category_metrics:
                        category_metrics[taxonomy_id] = AverageMeter(Metrics.names())
                    category_metrics[taxonomy_id].update(_metrics)
            elif dataset_name == 'KITTI':
                partial = data.cuda() if args.use_gpu else data
                ret = base_model(partial)
                dense_points = ret[-1]
                target_path = os.path.join(args.experiment_path, 'vis_result')
                if not os.path.exists(target_path):
                    os.mkdir(target_path)
                misc.visualize_KITTI(
                    os.path.join(target_path, f'{model_id}_{idx:03d}'),
                    [partial[0].cpu(), dense_points[0].cpu()]
                )
                continue
            else:
                raise NotImplementedError(f'Train phase do not support {dataset_name}')

            if (idx+1) % 200 == 0:
                print_log('Test[%d/%d] Taxonomy = %s Sample = %s Losses = %s Metrics = %s' %
                            (idx + 1, n_samples, taxonomy_id, model_id, ['%.4f' % l for l in test_losses.val()], 
                            ['%.4f' % m for m in _metrics]), logger=logger)
        if dataset_name == 'KITTI':
            return
        for _,v in category_metrics.items():
            test_metrics.update(v.avg())
        print_log('[TEST] Metrics = %s' % (['%.4f' % m for m in test_metrics.avg()]), logger=logger)

    if export_artifacts:
        _write_epoch_artifacts(artifacts_root, args.exp_name, 'test', epoch, rows)

    # Print testing results
    try:
        shapenet_dict = json.load(open('./data/shapenet_synset_dict.json', 'r'))
    except (FileNotFoundError, json.JSONDecodeError):
        shapenet_dict = {}
    print_log('============================ TEST RESULTS ============================',logger=logger)
    msg = ''
    msg += 'Taxonomy\t'
    msg += '#Sample\t'
    for metric in test_metrics.items:
        msg += metric + '\t'
    msg += '#ModelName\t'
    print_log(msg, logger=logger)


    for taxonomy_id in category_metrics:
        msg = ''
        msg += (taxonomy_id + '\t')
        msg += (str(category_metrics[taxonomy_id].count(0)) + '\t')
        for value in category_metrics[taxonomy_id].avg():
            msg += '%.3f \t' % value
        msg += shapenet_dict.get(taxonomy_id, taxonomy_id) + '\t'
        print_log(msg, logger=logger)

    msg = ''
    msg += 'Overall \t\t'
    for value in test_metrics.avg():
        msg += '%.3f \t' % value
    print_log(msg, logger=logger)
    return 
