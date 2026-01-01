"""
Main training script for computer use agent.

Usage:
    python scripts/train.py --config config/dgx_config.yaml
"""

import sys
import argparse
from pathlib import Path
import yaml
import torch
from transformers import get_cosine_schedule_with_warmup

from src.models.qwen_vlm import Qwen2VLForComputerUse
from src.data.dataset import create_dataloaders
from src.training.trainer import Trainer
from src.training.loss import ComputerUseAgentLoss


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_optimizer(model, config: dict):
    """Create optimizer from config."""
    optimizer_config = config['training']

    # Get trainable parameters
    trainable_params = [p for p in model.model.parameters() if p.requires_grad]

    if optimizer_config['optimizer'].lower() == 'adamw':
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=optimizer_config['learning_rate'],
            betas=(optimizer_config['adam_beta1'], optimizer_config['adam_beta2']),
            eps=optimizer_config['adam_epsilon'],
            weight_decay=optimizer_config['weight_decay']
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_config['optimizer']}")

    return optimizer


def create_scheduler(optimizer, train_loader, config: dict):
    """Create learning rate scheduler."""
    training_config = config['training']

    # Calculate total steps
    total_steps = (
        len(train_loader) *
        training_config['num_epochs'] //
        training_config['gradient_accumulation_steps']
    )

    warmup_steps = int(total_steps * training_config['warmup_ratio'])

    if training_config['lr_scheduler_type'] == 'cosine':
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
    else:
        raise ValueError(f"Unsupported scheduler: {training_config['lr_scheduler_type']}")

    return scheduler


def main():
    parser = argparse.ArgumentParser(description='Train computer use agent')
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to configuration YAML file'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--local',
        action='store_true',
        help='Run in local mode (smaller batch, no wandb)'
    )

    args = parser.parse_args()

    # Load configuration
    print("=" * 80)
    print("Computer Use Agent Training")
    print("=" * 80)

    config = load_config(args.config)
    print(f"\n✓ Loaded config from {args.config}")

    # Override for local testing
    if args.local:
        print("\n⚠ Running in LOCAL mode:")
        config['training']['batch_size'] = 2
        config['training']['gradient_accumulation_steps'] = 2
        config['data']['num_workers'] = 0
        config['logging']['use_wandb'] = False
        print("  - Batch size: 2")
        print("  - Gradient accumulation: 2")
        print("  - No wandb logging")

    # Setup device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\n✓ Using CUDA: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"\n✓ Using MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        print(f"\n✓ Using CPU")

    # Create dataloaders
    print("\n" + "=" * 80)
    print("Creating DataLoaders")
    print("=" * 80)

    data_config = config['data']

    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=data_config['data_dir'],
        batch_size=config['training']['batch_size'],
        history_length=data_config['history_length'],
        train_ratio=data_config['train_ratio'],
        val_ratio=data_config['val_ratio'],
        test_ratio=data_config['test_ratio'],
        num_workers=data_config['num_workers'],
        target_image_size=tuple(data_config['target_image_size']),
        apply_augmentation_train=data_config['apply_augmentation_train']
    )

    print(f"\n✓ DataLoaders created")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")

    # Initialize model
    print("\n" + "=" * 80)
    print("Initializing Model")
    print("=" * 80)

    model_config = config['model']

    if args.resume:
        print(f"Loading checkpoint from {args.resume}...")
        model = Qwen2VLForComputerUse.from_pretrained(
            args.resume,
            base_model_name=model_config['name']
        )
    else:
        model = Qwen2VLForComputerUse(
            model_name=model_config['name'],
            use_lora=model_config['use_lora'],
            lora_r=model_config['lora_r'],
            lora_alpha=model_config['lora_alpha'],
            lora_dropout=model_config['lora_dropout'],
            lora_target_modules=model_config.get('lora_target_modules'),
            load_in_8bit=model_config['load_in_8bit'],
            device_map=model_config['device_map']
        )

    model.print_model_info()

    # Create optimizer
    print("\n" + "=" * 80)
    print("Setting up Optimizer & Scheduler")
    print("=" * 80)

    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, train_loader, config)

    print(f"\n✓ Optimizer: {config['training']['optimizer']}")
    print(f"  Learning rate: {config['training']['learning_rate']}")
    print(f"  Weight decay: {config['training']['weight_decay']}")
    print(f"\n✓ Scheduler: {config['training']['lr_scheduler_type']}")
    print(f"  Warmup ratio: {config['training']['warmup_ratio']}")

    # Create loss function
    loss_config = config['loss']
    loss_fn = ComputerUseAgentLoss(
        lambda_lm=loss_config['lambda_lm'],
        lambda_action=loss_config.get('lambda_action', 0.5),
        lambda_coords=loss_config.get('lambda_coords', 1.0),
        parse_outputs=loss_config.get('parse_outputs', False)
    )

    # Create trainer
    print("\n" + "=" * 80)
    print("Initializing Trainer")
    print("=" * 80)

    logging_config = config['logging']

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        config=config,
        output_dir=logging_config['output_dir'],
        use_wandb=logging_config['use_wandb'],
        gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],
        max_grad_norm=config['training']['max_grad_norm'],
        eval_every_n_epochs=logging_config['eval_every_n_epochs'],
        save_every_n_epochs=logging_config['save_every_n_epochs'],
        save_total_limit=logging_config['save_total_limit']
    )

    print(f"\n✓ Trainer initialized")
    print(f"  Output directory: {logging_config['output_dir']}")
    print(f"  Experiment name: {logging_config['experiment_name']}")
    print(f"  Using W&B: {logging_config['use_wandb']}")
    print(f"  Gradient accumulation steps: {config['training']['gradient_accumulation_steps']}")
    print(f"  Effective batch size: {config['training']['batch_size'] * config['training']['gradient_accumulation_steps']}")

    # Training summary
    print("\n" + "=" * 80)
    print("Training Summary")
    print("=" * 80)

    total_steps = (
        len(train_loader) *
        config['training']['num_epochs'] //
        config['training']['gradient_accumulation_steps']
    )

    print(f"\nEpochs: {config['training']['num_epochs']}")
    print(f"Total steps: {total_steps}")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    # Estimate time
    print(f"\nEstimated time per epoch: ~5-10 minutes")
    print(f"Estimated total time: ~{config['training']['num_epochs'] * 7.5 / 60:.1f} hours")

    # Start training
    print("\n" + "=" * 80)
    print("Starting Training")
    print("=" * 80)

    trainer.train(num_epochs=config['training']['num_epochs'])

    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)

    print(f"\n✓ Best validation loss: {trainer.best_val_loss:.4f}")
    print(f"✓ Checkpoints saved to: {logging_config['output_dir']}")

    # Save final model
    final_checkpoint = Path(logging_config['output_dir']) / "final_model"
    trainer.save_checkpoint("final_model")
    print(f"✓ Final model saved to: {final_checkpoint}")

    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
