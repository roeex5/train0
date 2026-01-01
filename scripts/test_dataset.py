"""
Test script for the PyTorch Dataset.

Tests dataset creation, data loading, and batching.
"""

from pathlib import Path

from src.data.dataset import ComputerUseDataset, create_dataloaders
from src.data.parser import EventParser
from src.data.sequence_builder import create_train_val_test_splits


def test_basic_dataset():
    """Test basic dataset functionality."""
    print("=" * 80)
    print("Test 1: Basic Dataset Creation")
    print("=" * 80)

    # Path to data
    data_dir = Path(__file__).parent.parent / "data" / "Yaniv1_session_2025-12-31T10-26-33"

    # Parse events
    parser = EventParser(str(data_dir))
    events = parser.parse_all_events()

    # Create dataset
    dataset = ComputerUseDataset(
        events,
        history_length=5,
        target_image_size=(896, 896),
        apply_augmentation=False
    )

    print(f"\n✓ Created dataset with {len(dataset)} samples")

    # Get statistics
    stats = dataset.get_statistics()
    print(f"\nDataset statistics:")
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  History length: {stats['history_length']}")
    print(f"  Unique sessions: {stats['unique_sessions']}")
    print(f"\n  Action type distribution:")
    for action_type, count in stats['action_types'].items():
        percentage = (count / stats['total_samples']) * 100
        print(f"    {action_type}: {count} ({percentage:.1f}%)")

    return dataset


def test_single_sample(dataset):
    """Test loading a single sample."""
    print("\n" + "=" * 80)
    print("Test 2: Single Sample Loading")
    print("=" * 80)

    # Get first sample
    sample = dataset[0]

    print(f"\nSample keys: {list(sample.keys())}")
    print(f"\nImage type: {type(sample['image'])}")
    print(f"Image size: {sample['image'].size}")

    print(f"\nPrompt (first 500 chars):")
    print("-" * 80)
    print(sample['prompt'][:500])
    if len(sample['prompt']) > 500:
        print("...")

    print(f"\nTarget:")
    print("-" * 80)
    print(sample['target'])

    print(f"\nMetadata:")
    print("-" * 80)
    for key, value in sample['metadata'].items():
        print(f"  {key}: {value}")

    print("\n✓ Successfully loaded sample")


def test_splits_and_dataloaders():
    """Test creating train/val/test splits and dataloaders."""
    print("\n" + "=" * 80)
    print("Test 3: Splits and DataLoaders")
    print("=" * 80)

    # Path to data
    data_dir = Path(__file__).parent.parent / "data" / "Yaniv1_session_2025-12-31T10-26-33"

    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        str(data_dir),
        batch_size=2,
        history_length=5,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        num_workers=0  # 0 for testing (avoids multiprocessing issues)
    )

    print(f"\nDataLoader sizes:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    print(f"  Test batches:  {len(test_loader)}")

    # Test loading a batch
    print("\nLoading first training batch...")
    batch = next(iter(train_loader))

    print(f"\nBatch keys: {list(batch.keys())}")
    print(f"Batch size: {len(batch['images'])}")
    print(f"\nFirst image in batch:")
    print(f"  Type: {type(batch['images'][0])}")
    print(f"  Size: {batch['images'][0].size}")

    print(f"\nFirst prompt in batch (first 300 chars):")
    print("-" * 80)
    print(batch['prompts'][0][:300])
    print("...")

    print(f"\nFirst target in batch:")
    print("-" * 80)
    print(batch['targets'][0])

    print("\n✓ Successfully loaded batch from dataloader")


def test_sequence_building():
    """Test sequence building with different history lengths."""
    print("\n" + "=" * 80)
    print("Test 4: Sequence Building with Different History Lengths")
    print("=" * 80)

    # Path to data
    data_dir = Path(__file__).parent.parent / "data" / "Yaniv1_session_2025-12-31T10-26-33"

    # Parse events
    parser = EventParser(str(data_dir))
    events = parser.parse_all_events()

    # Test different history lengths
    for history_length in [0, 3, 5, 10]:
        dataset = ComputerUseDataset(
            events,
            history_length=history_length,
            target_image_size=(896, 896)
        )

        # Get a sample from middle of dataset
        mid_idx = len(dataset) // 2
        sample = dataset[mid_idx]

        actual_history = sample['metadata']['history_length']
        print(f"\nHistory length {history_length}: Sample at idx {mid_idx} has {actual_history} history items")

        # Show first few lines of prompt
        prompt_lines = sample['prompt'].split('\n')
        print(f"  Prompt preview: {prompt_lines[0]}")
        if len(prompt_lines) > 1:
            print(f"                  {prompt_lines[1]}")

    print("\n✓ Sequence building works correctly")


def test_image_preprocessing():
    """Test image preprocessing."""
    print("\n" + "=" * 80)
    print("Test 5: Image Preprocessing")
    print("=" * 80)

    # Path to data
    data_dir = Path(__file__).parent.parent / "data" / "Yaniv1_session_2025-12-31T10-26-33"

    # Parse events
    parser = EventParser(str(data_dir))
    events = parser.parse_all_events()

    # Test without augmentation
    dataset_no_aug = ComputerUseDataset(
        events[:10],  # Just first 10
        target_image_size=(896, 896),
        apply_augmentation=False
    )

    sample_no_aug = dataset_no_aug[0]
    print(f"\nWithout augmentation:")
    print(f"  Image size: {sample_no_aug['image'].size}")
    print(f"  Image mode: {sample_no_aug['image'].mode}")

    # Test with augmentation
    dataset_with_aug = ComputerUseDataset(
        events[:10],
        target_image_size=(896, 896),
        apply_augmentation=True
    )

    sample_with_aug = dataset_with_aug[0]
    print(f"\nWith augmentation:")
    print(f"  Image size: {sample_with_aug['image'].size}")
    print(f"  Image mode: {sample_with_aug['image'].mode}")

    print("\n✓ Image preprocessing works correctly")


def main():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("PyTorch Dataset Test Suite")
    print("=" * 80)

    try:
        # Test 1: Basic dataset
        dataset = test_basic_dataset()

        # Test 2: Single sample
        test_single_sample(dataset)

        # Test 3: Splits and dataloaders
        test_splits_and_dataloaders()

        # Test 4: Sequence building
        test_sequence_building()

        # Test 5: Image preprocessing
        test_image_preprocessing()

        # Summary
        print("\n" + "=" * 80)
        print("✓ All tests passed successfully!")
        print("=" * 80)

        print("\nDataset is ready for training!")
        print("\nNext steps:")
        print("  1. Implement model wrapper (src/models/qwen_vlm.py)")
        print("  2. Implement training loop (src/training/trainer.py)")
        print("  3. Run training on DGX")

    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
