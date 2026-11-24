#!/usr/bin/env python
"""
Train RESPECT and extract embeddings.

Usage:
    One GPU:
        python main.py --config config.yaml
    Several GPUs (DDP):
        torchrun --nproc_per_node=N main.py --config config.yaml
    Override config values:
        python main.py --config config.yaml --training.n_epochs 200 --optimizer.lr 0.0001
"""

import argparse
import glob
import os
import shutil
import sys
import tempfile
from datetime import datetime

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from respect.builder import (
    build_model, build_training_components, resolve_padding, restframe_wave_range,
)
from respect.config import apply_overrides, load_config
from respect.dataset import SpectrumDataset
from respect.trainer import ContrastiveTrainer


def setup_distributed():
    """Initialize DDP if started by torchrun. Returns (rank, local_rank, world_size)."""
    if 'RANK' not in os.environ:
        return 0, 0, 1
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')
    return dist.get_rank(), local_rank, dist.get_world_size()


def load_env_file(path):
    """Set environment variables from the KEY=VALUE lines of a file, if it exists."""
    if not os.path.isfile(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, _, value = line.partition('=')
                os.environ.setdefault(key.strip(), value.strip())


def resolve_checkpoint_path(cfg):
    """The checkpoint for embedding extraction: ``inference.checkpoint``, or
    the newest checkpoint of ``training.save_path``."""
    explicit = cfg.get('inference', {}).get('checkpoint')
    if explicit is not None:
        return explicit
    save_path = cfg['training']['save_path']
    checkpoints = sorted(glob.glob(os.path.join(save_path, 'checkpoint_epoch*.pt')))
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoints found in {save_path}. "
            f"Train first or set inference.checkpoint explicitly.")
    return checkpoints[-1]


def build_dataset(cfg, data_file):
    return SpectrumDataset(
        data_file,
        z_min=cfg['data'].get('z_min'),
        z_max=cfg['data'].get('z_max'),
        snr_min=cfg['data'].get('snr_min'),
        snr_max=cfg['data'].get('snr_max'),
    )


def main():
    rank, local_rank, world_size = setup_distributed()
    is_main = rank == 0
    is_distributed = world_size > 1

    parser = argparse.ArgumentParser(description='RESPECT training and embedding extraction')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML config file')
    args, overrides = parser.parse_known_args()

    cfg = load_config(args.config)
    if overrides:
        apply_overrides(cfg, overrides)

    mode = cfg.get('mode', 'train')
    valid_modes = ('train', 'embed', 'train+embed')
    if mode not in valid_modes:
        raise ValueError(f"Invalid mode '{mode}'. Must be one of {valid_modes}")

    debug = bool(cfg.get('debug', False))
    if is_main and debug:
        print('[DEBUG MODE] log redirection, swanlab, and config dump disabled; '
              'checkpoint_every forced to 1')

    # ---- Create save_path and redirect stdout / stderr (rank 0 only) ----
    save_path = cfg['training']['save_path']
    os.makedirs(save_path, exist_ok=True)

    log_file = None
    if is_main and not debug:
        log_file = open(os.path.join(save_path, 'training_log.txt'), 'a', buffering=1)
        sys.stdout = log_file
        sys.stderr = log_file

    if is_main:
        print(f'Code started at: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        print(f'Mode: {mode}')
        if is_distributed:
            print(f'Distributed training: {world_size} GPUs')
        # Save the resolved config (after the overrides) with the run.
        if not debug:
            with open(os.path.join(save_path, 'config.yaml'), 'w') as f:
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        print('=' * 60)
        print('Resolved configuration:')
        print('=' * 60)
        print(yaml.dump(cfg, default_flow_style=False))
        print('=' * 60)

    # ---- SwanLab experiment tracking (rank 0 only) ----
    swanlab_module = None
    swanlab_tmp_logdir = None
    use_swanlab = (not debug) and cfg['training'].get('use_swanlab', False)
    if use_swanlab and is_main and mode in ('train', 'train+embed'):
        import swanlab

        # Credentials come from the environment (SWANLAB_API_KEY, and
        # optionally SWANLAB_PROJECT / SWANLAB_WORKSPACE), or from a KEY=VALUE
        # file; a relative path is relative to the config file.
        sl_cfg = cfg.get('swanlab') or {}
        env_file = sl_cfg.get('env_file', '.env')
        if not os.path.isabs(env_file):
            env_file = os.path.join(
                os.path.dirname(os.path.abspath(args.config)), env_file)
        load_env_file(env_file)
        api_key = os.environ.get('SWANLAB_API_KEY')
        if api_key:
            swanlab.login(api_key=api_key)

        # With logdir null, use a temporary directory and remove it at the end.
        logdir = sl_cfg.get('logdir')
        if logdir is None:
            swanlab_tmp_logdir = tempfile.mkdtemp(prefix='swanlab_')
            logdir = swanlab_tmp_logdir

        swanlab.init(
            project=os.environ.get('SWANLAB_PROJECT', 'respect'),
            workspace=os.environ.get('SWANLAB_WORKSPACE'),
            experiment_name=sl_cfg.get('experiment_name'),
            description=sl_cfg.get('description'),
            config=cfg,
            logdir=logdir,
            mode=sl_cfg.get('mode', 'cloud'),
        )
        swanlab_module = swanlab
        print('SwanLab experiment tracking initialized.')

    # ================================================================== #
    #  Train phase                                                        #
    # ================================================================== #
    if mode in ('train', 'train+embed'):
        # Under DDP each process uses its own GPU.
        if is_distributed:
            device = f'cuda:{local_rank}'
        else:
            device = cfg['training'].get('device', 'cpu')

        dataset = build_dataset(cfg, cfg['data']['file'])
        batch_size = cfg['training']['batch_size']

        # The native grid feeds the augmentation; the extended grid feeds the
        # model (random phase padding).
        wave_native = dataset.wave.to(device)
        wavelength, pad_pixels, grid_log_step = resolve_padding(cfg, wave_native)
        if is_main and pad_pixels > 0:
            print(f'Phase padding: {pad_pixels} px blueward grid extension '
                  f'({wave_native.size(0)} -> {wavelength.size(0)} px).')

        sampler = None
        if is_distributed:
            sampler = DistributedSampler(dataset, num_replicas=world_size,
                                         rank=rank, shuffle=True)
        train_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=cfg['training'].get('num_workers', 0),
            pin_memory=(device != 'cpu'),
        )

        model = build_model(cfg, wavelength,
                            restframe_range=restframe_wave_range(dataset, wavelength),
                            pad_pixels=pad_pixels)
        augmentation, loss_fn, optimizer, scheduler = build_training_components(
            cfg, model, wave_native, pad_pixels, grid_log_step, device,
            verbose=is_main)

        trainer = ContrastiveTrainer(
            model=model,
            dataloader=train_loader,
            augmentation=augmentation,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            save_path=save_path,
            mode='train',
            logger=swanlab_module,
            checkpoint_every=1 if debug else int(cfg['training'].get('checkpoint_every', 1)),
            compile_model=bool(cfg['training'].get('compile', False)),
        )
        trainer.train(
            n_epochs=cfg['training']['n_epochs'],
            log_interval=cfg['training'].get('log_interval', 1),
            resume=bool(cfg['training'].get('resume', True)),
        )
        if is_main:
            print('Training complete.')

    # ================================================================== #
    #  Embed phase (one process: rank 0 only)                             #
    # ================================================================== #
    if mode in ('embed', 'train+embed') and is_main:
        inf_cfg = cfg.get('inference') or {}
        inf_device = inf_cfg.get('device', cfg['training'].get('device', 'cpu'))
        inf_batch_size = inf_cfg.get('batch_size',
                                     cfg['training'].get('batch_size', 256))
        inf_data_file = inf_cfg.get('data_file') or cfg['data']['file']
        inf_num_workers = inf_cfg.get('num_workers',
                                      cfg['training'].get('num_workers', 0))
        output_file = (inf_cfg.get('output_file')
                       or os.path.join(save_path, 'embeddings.fits'))

        if os.path.exists(output_file) and not inf_cfg.get('overwrite', True):
            print(f'Embeddings already exist at {output_file} and '
                  f'inference.overwrite is false; skipping embedding.')
        else:
            # After training, prefer the checkpoint of the final epoch; fall
            # back to the newest one on disk when it is missing (e.g. n_epochs
            # was lowered between runs).
            checkpoint_path = None
            if mode == 'train+embed' and inf_cfg.get('checkpoint') is None:
                final_path = os.path.join(
                    save_path, f'checkpoint_epoch{cfg["training"]["n_epochs"]:04d}.pt')
                if os.path.exists(final_path):
                    checkpoint_path = final_path
            if checkpoint_path is None:
                checkpoint_path = resolve_checkpoint_path(cfg)

            print('=' * 60)
            print('Starting embedding extraction...')
            print(f'  Checkpoint : {checkpoint_path}')
            print(f'  Data file  : {inf_data_file}')
            print(f'  Device     : {inf_device}')
            print(f'  Batch size : {inf_batch_size}')
            print('=' * 60)

            inf_dataset = build_dataset(cfg, inf_data_file)
            inf_loader = DataLoader(
                inf_dataset,
                batch_size=inf_batch_size,
                shuffle=False,
                num_workers=inf_num_workers,
                pin_memory=(inf_device != 'cpu'),
            )
            # The same grid extension as in training: the wavelength buffer of
            # the checkpoint has the extended length. Inputs of the native
            # length are padded inside the model.
            inf_wavelength, inf_pad, _ = resolve_padding(
                cfg, inf_dataset.wave.to(inf_device))
            inf_model = build_model(
                cfg, inf_wavelength,
                restframe_range=restframe_wave_range(inf_dataset, inf_wavelength),
                pad_pixels=inf_pad)

            trainer = ContrastiveTrainer(
                model=inf_model,
                dataloader=inf_loader,
                device=inf_device,
                save_path=save_path,
                mode='embed',
            )
            trainer.load_checkpoint(checkpoint_path)
            trainer.embed(output_file=output_file)
            print('Embedding extraction complete.')

    if swanlab_module is not None:
        swanlab_module.finish()
        if swanlab_tmp_logdir is not None:
            shutil.rmtree(swanlab_tmp_logdir, ignore_errors=True)
        print('SwanLab experiment finished.')

    if log_file is not None:
        log_file.close()

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
