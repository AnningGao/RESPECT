import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from astropy.table import Table


class ContrastiveTrainer:
    """Contrastive training and embedding extraction of a SpectrumTransformer.

    Handles the training loop (gradient steps, loss curve, checkpoints,
    resume) on one GPU or on several GPUs (DDP, started with ``torchrun``),
    and the extraction of the embeddings of a data set (always one process).

    Args:
        model: SpectrumTransformer instance.
        dataloader: torch DataLoader over a SpectrumDataset.
        augmentation: Augmentation instance (training only).
        loss_fn: contrastive loss, e.g. NTXentLoss (training only).
        optimizer: torch optimizer (training only).
        scheduler: optional learning-rate scheduler, stepped once per epoch.
        device: torch device.
        save_path: directory for checkpoints, the loss curve and embeddings.
        mode: 'train' or 'embed'.
        logger: optional object with a ``log(dict, step=...)`` method
            (e.g. the swanlab module).
        checkpoint_every: save a checkpoint every this many epochs.
        compile_model: wrap the training model in ``torch.compile``.
    """

    def __init__(self, model, dataloader, augmentation=None, loss_fn=None,
                 optimizer=None, scheduler=None, device='cpu', save_path=None,
                 mode='train', logger=None, checkpoint_every=1,
                 compile_model=False):
        if mode == 'train' and (augmentation is None or loss_fn is None
                                or optimizer is None):
            raise ValueError(
                "Training mode requires augmentation, loss_fn and optimizer.")
        if not isinstance(checkpoint_every, int) or checkpoint_every < 1:
            raise ValueError(
                f'checkpoint_every must be a positive int, got {checkpoint_every!r}')

        # Distributed state (set by torchrun through environment variables)
        self.rank = int(os.environ.get('RANK', 0))
        self.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        self.world_size = int(os.environ.get('WORLD_SIZE', 1))
        self.is_distributed = self.world_size > 1
        self.is_main = self.rank == 0

        self.model = model.to(device)
        # The unwrapped module. Checkpoints are saved and loaded through it
        # (state-dict keys without 'module.' / '_orig_mod.' prefixes); the
        # wrappers below share its parameters.
        self.raw_model = self.model
        if self.is_distributed and mode == 'train':
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model, device_ids=[self.local_rank])
        if compile_model and mode == 'train':
            # Compile after the DDP wrap. Embedding extraction stays eager.
            self.model = torch.compile(self.model)
            if self.is_main:
                print('torch.compile enabled (the first steps compile; '
                      'expect a warm-up of a few minutes).')

        self.dataloader = dataloader
        self.augmentation = augmentation
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_path = save_path
        self.mode = mode
        self.logger = logger
        self.checkpoint_every = checkpoint_every

    def _log(self, data, step=None):
        """Log metrics to the external logger (rank 0 only)."""
        if self.is_main and self.logger is not None:
            self.logger.log(data, step=step)

    # -------------------------------------------------------------- #
    #  Training                                                        #
    # -------------------------------------------------------------- #

    def compute_loss(self, batch):
        """Contrastive loss of one batch ``(spectra, snr, z)`` on device."""
        inputs, snr, z = batch
        views, z_views = self.augmentation(inputs, snr, z)
        cls_embeddings = self.model(views, z=z_views)[:, 0, :]
        # The projection head runs outside the wrapped forward, on the
        # unwrapped model (it shares the parameters).
        return self.loss_fn(self.raw_model.project(cls_embeddings))

    def _save_plot(self):
        """Draw the loss curve and save it to save_path (rank 0 only)."""
        if not self.is_main or self.save_path is None:
            return
        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        ax.plot(self.batch_losses, linewidth=0.5, alpha=0.6, label='Batch loss')
        # After a resume, epoch_avg_losses holds the full history but the
        # batch losses start at the resume; plot the epochs of this process.
        avg_tail = (self.epoch_avg_losses[-len(self.epoch_boundaries):]
                    if self.epoch_boundaries else [])
        for i, (boundary, avg_loss) in enumerate(zip(self.epoch_boundaries, avg_tail)):
            start = self.epoch_boundaries[i - 1] if i > 0 else 0
            ax.hlines(avg_loss, start, boundary, colors='red', linewidths=2,
                      label='Epoch avg' if i == 0 else None)
        ax.set_xlabel('Batch')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.legend(loc='upper right')
        fig.tight_layout()
        fig.savefig(os.path.join(self.save_path, 'loss_curve.png'), dpi=150)
        plt.close(fig)

    def _save_checkpoint(self, epoch):
        """Save the training state to save_path (rank 0 only)."""
        if self.is_main and self.save_path is not None:
            ckpt = {
                'epoch': epoch,
                'global_step': self._global_step,
                'model_state_dict': self.raw_model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'epoch_losses': self.epoch_avg_losses,
            }
            if self.scheduler is not None:
                ckpt['scheduler_state_dict'] = self.scheduler.state_dict()
            torch.save(ckpt, os.path.join(self.save_path, f'checkpoint_epoch{epoch:04d}.pt'))
        if self.is_distributed:
            dist.barrier()

    def _resume_latest(self):
        """Restore the newest loadable checkpoint of save_path.

        Returns the completed epoch, or None when there is no checkpoint. A
        file that cannot be read (e.g. a job stopped during the save) is
        skipped in favour of an older one. A checkpoint whose weights do not
        match the model raises an error.
        """
        if self.save_path is None:
            return None
        paths = sorted(glob.glob(os.path.join(self.save_path, 'checkpoint_epoch*.pt')))
        for path in reversed(paths):
            try:
                ckpt = torch.load(path, map_location=self.device, weights_only=False)
            except Exception as e:
                if self.is_main:
                    print(f'Checkpoint {path} unreadable ({e}); trying an older one.')
                continue
            self.raw_model.load_state_dict(ckpt['model_state_dict'])
            if 'optimizer_state_dict' in ckpt:
                self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            if self.scheduler is not None and 'scheduler_state_dict' in ckpt:
                self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            self.epoch_avg_losses = list(ckpt.get('epoch_losses', []))
            completed = int(ckpt['epoch'])
            self._global_step = ckpt.get('global_step',
                                         completed * len(self.dataloader))
            if self.is_main:
                print(f'Resumed from {path} (completed epoch {completed}).')
            if self.is_distributed:
                dist.barrier()
            return completed
        return None

    def train_epoch(self, epoch, log_interval=1):
        """Run one training epoch. Returns the average loss."""
        # Give each epoch a different shuffle under DDP.
        if hasattr(self.dataloader.sampler, 'set_epoch'):
            self.dataloader.sampler.set_epoch(epoch)

        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in self.dataloader:
            self.optimizer.zero_grad()
            batch = tuple(b.to(self.device) for b in batch)
            loss = self.compute_loss(batch)
            loss.backward()
            self.optimizer.step()

            batch_loss = loss.item()
            total_loss += batch_loss
            n_batches += 1
            self.batch_losses.append(batch_loss)
            self._global_step += 1
            self._log({"batch_loss": batch_loss}, step=self._global_step)
            if self.is_main and n_batches % log_interval == 0:
                print(f'Batch {n_batches} | Loss: {batch_loss:.6f}')

        if self.scheduler is not None:
            self.scheduler.step()

        avg_loss = total_loss / max(n_batches, 1)
        self.epoch_boundaries.append(len(self.batch_losses))
        self.epoch_avg_losses.append(avg_loss)
        self._save_plot()
        return avg_loss

    def train(self, n_epochs, log_interval=1, resume=True):
        """Train until ``n_epochs`` epochs are complete.

        Args:
            n_epochs: total number of epochs of the run.
            log_interval: print the loss every this many batches.
            resume: if True, continue from the newest checkpoint of save_path
                (and do nothing when it already reached n_epochs). If False,
                train from scratch.
        """
        self.batch_losses = []
        self.epoch_avg_losses = []
        self.epoch_boundaries = []  # batch index at the end of each epoch
        self._global_step = 0

        start_epoch = 1
        if resume:
            completed = self._resume_latest()
            if completed is not None:
                if completed >= n_epochs:
                    if self.is_main:
                        print(f'Checkpoint epoch {completed} >= n_epochs {n_epochs}; '
                              f'training already complete - skipping.')
                    return
                start_epoch = completed + 1
        if self.is_main and start_epoch == 1:
            print(f'No resumable checkpoint in {self.save_path}; training from scratch.'
                  if resume else 'resume disabled; training from scratch.')

        for epoch in range(start_epoch, n_epochs + 1):
            avg_loss = self.train_epoch(epoch, log_interval=log_interval)
            # Always save the final epoch, also when n_epochs is not a
            # multiple of checkpoint_every.
            if epoch % self.checkpoint_every == 0 or epoch == n_epochs:
                self._save_checkpoint(epoch)
            if self.is_main:
                lr = self.optimizer.param_groups[0]['lr']
                print(f'Epoch {epoch}/{n_epochs} | Loss: {avg_loss:.6f} | LR: {lr:.2e}')
                self._log({"epoch_avg_loss": avg_loss, "learning_rate": lr,
                           "epoch": epoch}, step=self._global_step)

    # -------------------------------------------------------------- #
    #  Embedding extraction (one process)                              #
    # -------------------------------------------------------------- #

    def load_checkpoint(self, checkpoint_path):
        """Load the model weights from a checkpoint file."""
        print(f'Loading checkpoint: {checkpoint_path}')
        ckpt = torch.load(checkpoint_path, map_location=self.device,
                          weights_only=False)
        self.raw_model.load_state_dict(ckpt['model_state_dict'])
        print(f'  Loaded model from epoch {ckpt.get("epoch", "unknown")}')
        if ckpt.get('epoch_losses'):
            print(f'  Final training loss: {ckpt["epoch_losses"][-1]:.6f}')

    @torch.no_grad()
    def embed(self, output_file=None):
        """Extract the embedding of every spectrum of the dataloader.

        The embedding is the CLS output of the encoder (before the projection
        head). The result is written to a FITS table with the columns
        TARGETID, TARGET_RA, TARGET_DEC, Z, SNR and EMBEDDING.

        Args:
            output_file: path of the FITS file; default
                ``{save_path}/embeddings.fits``.

        Returns:
            numpy array of shape (N, d_model).
        """
        self.model.eval()

        all_embeddings = []
        n_samples = 0
        for batch in self.dataloader:
            inputs, _snr, z = (b.to(self.device) for b in batch)
            all_embeddings.append(self.model(inputs, z=z)[:, 0, :].cpu())
            n_samples += inputs.size(0)
            if n_samples % 10000 < inputs.size(0):
                print(f'  Embedded {n_samples} spectra...')

        embeddings = torch.cat(all_embeddings, dim=0).numpy()
        print(f'Embedding complete: {embeddings.shape[0]} spectra, '
              f'{embeddings.shape[1]} dimensions.')

        if output_file is None:
            output_file = os.path.join(self.save_path, 'embeddings.fits')
        dataset = self.dataloader.dataset
        table = Table()
        table['TARGETID'] = dataset.target_id.numpy()
        table['TARGET_RA'] = dataset.ra.numpy()
        table['TARGET_DEC'] = dataset.dec.numpy()
        table['Z'] = dataset.z.numpy()
        table['SNR'] = dataset.snr.numpy()
        table['EMBEDDING'] = np.array(embeddings, dtype=np.float32)
        os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
        table.write(output_file, format='fits', overwrite=True)
        print(f'Embeddings saved to: {output_file}')
        return embeddings
