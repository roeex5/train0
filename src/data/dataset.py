"""
PyTorch Dataset for computer use agent training.

Integrates event parsing, image preprocessing, and sequence building.
"""

from typing import Optional, Dict, List, Tuple
from pathlib import Path
import torch
from torch.utils.data import Dataset
from PIL import Image

from .parser import EventParser, ParsedEvent
from .sequence_builder import SequenceBuilder, SequenceSample, create_train_val_test_splits
from .image_preprocessing import ImagePreprocessor


class ComputerUseDataset(Dataset):
    """PyTorch Dataset for computer use agent training."""

    def __init__(
        self,
        events: List[ParsedEvent],
        history_length: int = 5,
        image_processor: Optional[callable] = None,
        target_image_size: Tuple[int, int] = (896, 896),
        apply_augmentation: bool = False,
        include_window_context: bool = True,
        include_timestamps: bool = True
    ):
        """
        Initialize dataset.

        Args:
            events: List of parsed events (sorted by timestamp)
            history_length: Number of previous actions to include
            image_processor: Optional image processor (e.g., from transformers)
                           If None, will use built-in ImagePreprocessor
            target_image_size: Target size for images if using built-in preprocessor
            apply_augmentation: Whether to apply data augmentation
            include_window_context: Whether to include app/URL in prompts
            include_timestamps: Whether to include time deltas in prompts
        """
        self.events = events
        self.history_length = history_length
        self.image_processor = image_processor
        self.apply_augmentation = apply_augmentation
        self.include_window_context = include_window_context
        self.include_timestamps = include_timestamps

        # Build sequences
        self.sequence_builder = SequenceBuilder(history_length=history_length)
        self.samples = self.sequence_builder.build_sequences(events)

        # Setup image preprocessing if no custom processor provided
        if image_processor is None:
            self.image_preprocessor = ImagePreprocessor(
                target_size=target_image_size,
                apply_augmentation=apply_augmentation
            )
        else:
            self.image_preprocessor = None

        print(f"Dataset initialized with {len(self.samples)} samples")

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        """
        Get a single sample.

        Args:
            idx: Sample index

        Returns:
            Dictionary with:
                - 'image': PIL Image or processed image tensor
                - 'prompt': Text prompt with action history
                - 'target': Target action JSON string
                - 'metadata': Additional metadata
        """
        sample = self.samples[idx]

        # Load image from the PREVIOUS event (before the action)
        # This prevents the model from seeing the result of the action it's predicting
        image_path = sample.screenshot_event.screenshot_path

        if self.image_processor is not None:
            # Use custom processor (e.g., from transformers)
            image = Image.open(image_path).convert('RGB')
        elif self.image_preprocessor is not None:
            # Use built-in preprocessor
            image = self.image_preprocessor(image_path)
        else:
            # Just load the image
            image = Image.open(image_path).convert('RGB')

        # Build prompt
        prompt = self.sequence_builder.build_prompt(
            sample,
            include_window_context=self.include_window_context,
            include_timestamps=self.include_timestamps
        )

        # Build target
        target = self.sequence_builder.build_target(sample.target_action)

        # Metadata
        metadata = {
            'timestamp': sample.current_event.action.timestamp,
            'session_id': sample.current_event.session_id,
            'action_type': sample.target_action.action_type,
            'screenshot_path': image_path,
            'screenshot_timestamp': sample.screenshot_event.action.timestamp,
            'history_length': len(sample.history),
            'note': 'Screenshot is from BEFORE the action (previous event)'
        }

        return {
            'image': image,
            'prompt': prompt,
            'target': target,
            'metadata': metadata
        }

    def get_statistics(self) -> Dict:
        """Get dataset statistics."""
        action_types = {}
        for sample in self.samples:
            action_type = sample.target_action.action_type
            action_types[action_type] = action_types.get(action_type, 0) + 1

        return {
            'total_samples': len(self.samples),
            'action_types': action_types,
            'history_length': self.history_length,
            'unique_sessions': len(set(s.current_event.session_id for s in self.samples))
        }


def create_dataloaders(
    data_dir: str,
    batch_size: int = 4,
    history_length: int = 5,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    num_workers: int = 0,
    image_processor: Optional[callable] = None,
    target_image_size: Tuple[int, int] = (896, 896),
    apply_augmentation_train: bool = False
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train, val, and test dataloaders from event directory.

    Args:
        data_dir: Path to directory with event JSON and JPG files
        batch_size: Batch size
        history_length: Number of previous actions to include
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        num_workers: Number of data loading workers
        image_processor: Optional custom image processor
        target_image_size: Target image size if using built-in preprocessor
        apply_augmentation_train: Whether to apply augmentation to training set

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Parse all events
    parser = EventParser(data_dir)
    events = parser.parse_all_events()

    # Create splits
    splits = create_train_val_test_splits(
        events,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        temporal_split=True
    )

    print(f"\nDataset splits:")
    print(f"  Train: {len(splits['train'])} events")
    print(f"  Val:   {len(splits['val'])} events")
    print(f"  Test:  {len(splits['test'])} events")

    # Create datasets
    train_dataset = ComputerUseDataset(
        splits['train'],
        history_length=history_length,
        image_processor=image_processor,
        target_image_size=target_image_size,
        apply_augmentation=apply_augmentation_train
    )

    val_dataset = ComputerUseDataset(
        splits['val'],
        history_length=history_length,
        image_processor=image_processor,
        target_image_size=target_image_size,
        apply_augmentation=False  # No augmentation for val
    )

    test_dataset = ComputerUseDataset(
        splits['test'],
        history_length=history_length,
        image_processor=image_processor,
        target_image_size=target_image_size,
        apply_augmentation=False  # No augmentation for test
    )

    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )

    return train_loader, val_loader, test_loader


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate function for batching samples.

    Args:
        batch: List of samples from __getitem__

    Returns:
        Batched dictionary
    """
    # Collect all fields
    images = [item['image'] for item in batch]
    prompts = [item['prompt'] for item in batch]
    targets = [item['target'] for item in batch]
    metadata = [item['metadata'] for item in batch]

    return {
        'images': images,  # List of PIL Images (to be processed by model's processor)
        'prompts': prompts,
        'targets': targets,
        'metadata': metadata
    }


class CachedDataset(ComputerUseDataset):
    """
    Dataset with cached preprocessed images for faster loading.

    Useful for training when you want to preprocess images once and reuse.
    """

    def __init__(self, cache_dir: str, *args, **kwargs):
        """
        Initialize cached dataset.

        Args:
            cache_dir: Directory to store cached images
            *args, **kwargs: Arguments for ComputerUseDataset
        """
        super().__init__(*args, **kwargs)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache = {}

    def __getitem__(self, idx: int) -> Dict:
        """Get sample with caching."""
        # Check cache
        if idx in self._cache:
            return self._cache[idx]

        # Get sample normally
        sample = super().__getitem__(idx)

        # Cache it
        self._cache[idx] = sample

        return sample

    def clear_cache(self):
        """Clear the in-memory cache."""
        self._cache.clear()
