"""
Training loop for computer use agent.

Handles training, validation, checkpointing, and logging.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional
from pathlib import Path
from tqdm import tqdm
import wandb
import json

from ..models.qwen_vlm import Qwen2VLForComputerUse
from .loss import ComputerUseAgentLoss, compute_metrics


class Trainer:
    """Trainer for computer use agent."""

    def __init__(
        self,
        model: Qwen2VLForComputerUse,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        loss_fn: Optional[nn.Module] = None,
        config: Optional[Dict] = None,
        output_dir: str = "checkpoints",
        use_wandb: bool = True,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        eval_every_n_epochs: int = 1,
        save_every_n_epochs: int = 1,
        save_total_limit: int = 3
    ):
        """
        Initialize trainer.

        Args:
            model: Qwen2.5-VL model wrapper
            train_loader: Training dataloader
            val_loader: Validation dataloader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            loss_fn: Loss function (defaults to ComputerUseAgentLoss)
            config: Training configuration
            output_dir: Directory for checkpoints
            use_wandb: Whether to use Weights & Biases logging
            gradient_accumulation_steps: Steps to accumulate gradients
            max_grad_norm: Maximum gradient norm for clipping
            eval_every_n_epochs: Evaluate every N epochs
            save_every_n_epochs: Save checkpoint every N epochs
            save_total_limit: Maximum number of checkpoints to keep
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn or ComputerUseAgentLoss()
        self.config = config or {}

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.use_wandb = use_wandb
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.eval_every_n_epochs = eval_every_n_epochs
        self.save_every_n_epochs = save_every_n_epochs
        self.save_total_limit = save_total_limit

        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float('inf')

        self.checkpoints = []  # Track saved checkpoints

    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.

        Returns:
            Dictionary with training metrics
        """
        self.model.model.train()

        total_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch_idx, batch in enumerate(progress_bar):
            # Forward pass
            images = batch['images']
            prompts = batch['prompts']
            targets = batch['targets']

            outputs = self.model(images, prompts, targets)

            # Compute loss
            loss_dict = self.loss_fn(outputs, targets, batch.get('metadata'))
            loss = loss_dict['loss']

            # Scale loss for gradient accumulation
            loss = loss / self.gradient_accumulation_steps

            # Backward pass
            loss.backward()

            # Gradient accumulation
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                # Gradient clipping
                if self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.model.parameters(),
                        self.max_grad_norm
                    )

                # Optimizer step
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()

                self.global_step += 1

            # Accumulate loss
            total_loss += loss.item() * self.gradient_accumulation_steps
            num_batches += 1

            # Update progress bar
            progress_bar.set_postfix({
                'loss': total_loss / num_batches,
                'lr': self.optimizer.param_groups[0]['lr']
            })

            # Log to wandb
            if self.use_wandb and (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                wandb.log({
                    'train/loss': loss.item() * self.gradient_accumulation_steps,
                    'train/learning_rate': self.optimizer.param_groups[0]['lr'],
                    'train/epoch': self.current_epoch,
                    'train/step': self.global_step
                })

        avg_loss = total_loss / num_batches

        return {'loss': avg_loss}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Run validation.

        Returns:
            Dictionary with validation metrics
        """
        self.model.model.eval()

        total_loss = 0.0
        num_batches = 0

        all_predictions = []
        all_targets = []

        progress_bar = tqdm(self.val_loader, desc="Validation")

        for batch in progress_bar:
            # Forward pass
            images = batch['images']
            prompts = batch['prompts']
            targets = batch['targets']

            outputs = self.model(images, prompts, targets)

            # Compute loss
            loss_dict = self.loss_fn(outputs, targets, batch.get('metadata'))
            loss = loss_dict['loss']

            total_loss += loss.item()
            num_batches += 1

            # Generate predictions for metrics
            # Note: This is expensive, so we might skip for large validation sets
            if num_batches <= 10:  # Only evaluate first 10 batches for speed
                for img, prompt in zip(images, prompts):
                    pred = self.model.generate_action(img, prompt, temperature=0.0)
                    all_predictions.append(pred)

                all_targets.extend(targets)

        avg_loss = total_loss / num_batches

        metrics = {'loss': avg_loss}

        # Compute additional metrics if we have predictions
        if all_predictions:
            additional_metrics = compute_metrics(all_predictions, all_targets)
            metrics.update(additional_metrics)

        return metrics

    def train(self, num_epochs: int):
        """
        Train for multiple epochs.

        Args:
            num_epochs: Number of epochs to train
        """
        print(f"\nStarting training for {num_epochs} epochs")
        print(f"Total steps: {num_epochs * len(self.train_loader) // self.gradient_accumulation_steps}")
        print(f"Output directory: {self.output_dir}")

        # Initialize wandb
        if self.use_wandb:
            wandb.init(
                project=self.config.get('wandb_project', 'computer-use-agent'),
                name=self.config.get('experiment_name', f'run_{self.current_epoch}'),
                config=self.config
            )

        for epoch in range(num_epochs):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_epoch()
            print(f"\nEpoch {epoch} - Train Loss: {train_metrics['loss']:.4f}")

            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train/epoch_loss': train_metrics['loss']
                })

            # Validate
            if (epoch + 1) % self.eval_every_n_epochs == 0:
                val_metrics = self.validate()
                print(f"Epoch {epoch} - Val Loss: {val_metrics['loss']:.4f}")

                if 'action_accuracy' in val_metrics:
                    print(f"Epoch {epoch} - Action Accuracy: {val_metrics['action_accuracy']:.2%}")
                if 'coord_mae' in val_metrics:
                    print(f"Epoch {epoch} - Coord MAE: {val_metrics['coord_mae']:.4f}")

                if self.use_wandb:
                    wandb.log({
                        'epoch': epoch,
                        'val/loss': val_metrics['loss'],
                        **{f'val/{k}': v for k, v in val_metrics.items() if k != 'loss'}
                    })

                # Save best model
                if val_metrics['loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['loss']
                    self.save_checkpoint(f"best_model_epoch{epoch}")
                    print(f"✓ Saved best model (val_loss: {self.best_val_loss:.4f})")

            # Save checkpoint
            if (epoch + 1) % self.save_every_n_epochs == 0:
                self.save_checkpoint(f"checkpoint_epoch{epoch}")

        print("\n✓ Training completed!")

        if self.use_wandb:
            wandb.finish()

    def save_checkpoint(self, name: str):
        """
        Save model checkpoint.

        Args:
            name: Checkpoint name
        """
        checkpoint_dir = self.output_dir / name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        self.model.save_pretrained(str(checkpoint_dir))

        # Save optimizer and scheduler
        torch.save({
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }, checkpoint_dir / "trainer_state.pt")

        # Track checkpoint
        self.checkpoints.append(checkpoint_dir)

        # Remove old checkpoints if exceeding limit
        if len(self.checkpoints) > self.save_total_limit:
            old_checkpoint = self.checkpoints.pop(0)
            if old_checkpoint.exists() and "best_model" not in str(old_checkpoint):
                import shutil
                shutil.rmtree(old_checkpoint)
                print(f"Removed old checkpoint: {old_checkpoint}")

    def load_checkpoint(self, checkpoint_dir: str):
        """
        Load checkpoint.

        Args:
            checkpoint_dir: Path to checkpoint directory
        """
        checkpoint_dir = Path(checkpoint_dir)

        # Load model
        self.model = Qwen2VLForComputerUse.from_pretrained(
            str(checkpoint_dir),
            base_model_name=self.model.model_name
        )

        # Load trainer state
        state_path = checkpoint_dir / "trainer_state.pt"
        if state_path.exists():
            state = torch.load(state_path)
            self.optimizer.load_state_dict(state['optimizer_state_dict'])
            if self.scheduler and state['scheduler_state_dict']:
                self.scheduler.load_state_dict(state['scheduler_state_dict'])
            self.current_epoch = state['epoch']
            self.global_step = state['global_step']
            self.best_val_loss = state['best_val_loss']

            print(f"✓ Loaded checkpoint from epoch {self.current_epoch}")
