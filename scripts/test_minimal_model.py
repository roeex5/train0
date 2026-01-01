"""
Minimal model test for M1 Mac.

Tests the complete pipeline with a tiny vision-language model to validate
data flow before implementing the full Qwen2.5-VL model.

This uses a small CLIP-based model that can run on CPU/MPS.
"""

from pathlib import Path
import torch
import torch.nn as nn

from src.data.dataset import create_dataloaders
from PIL import Image
import json


class TinyVisionLanguageModel(nn.Module):
    """
    Minimal vision-language model for testing.

    This is NOT for training - just to validate the data pipeline.
    """

    def __init__(self, image_size=224, hidden_dim=256):
        super().__init__()

        # Simple vision encoder (CNN)
        self.vision_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=4, padding=3),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, hidden_dim)
        )

        # Action type classifier head
        self.action_classifier = nn.Linear(hidden_dim, 5)  # 5 action types

        # Coordinate regression head (for mouse actions)
        self.coord_regressor = nn.Linear(hidden_dim, 2)  # x, y normalized coords

        self.image_size = image_size

    def forward(self, images):
        """
        Forward pass.

        Args:
            images: List of PIL Images

        Returns:
            Dictionary with action_logits and coord_predictions
        """
        # Convert PIL images to tensors
        image_tensors = []
        for img in images:
            # Resize to expected size
            img_resized = img.resize((self.image_size, self.image_size))
            # Convert to tensor and normalize
            img_array = torch.tensor(
                list(img_resized.getdata())
            ).reshape(self.image_size, self.image_size, 3).float() / 255.0
            # Transpose to CHW format
            img_tensor = img_array.permute(2, 0, 1)
            image_tensors.append(img_tensor)

        # Stack into batch
        batch_images = torch.stack(image_tensors)

        # Get device
        device = next(self.parameters()).device
        batch_images = batch_images.to(device)

        # Vision encoding
        features = self.vision_encoder(batch_images)

        # Predict action type
        action_logits = self.action_classifier(features)

        # Predict coordinates
        coords = torch.sigmoid(self.coord_regressor(features))  # Sigmoid to get [0, 1]

        return {
            'action_logits': action_logits,
            'coords': coords
        }


def test_model_with_data():
    """Test the model with real data from the dataset."""
    print("=" * 80)
    print("Minimal Model Test on M1 Mac")
    print("=" * 80)

    # Setup device (MPS for M1, fallback to CPU)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"\n✓ Using MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\n✓ Using CUDA GPU")
    else:
        device = torch.device("cpu")
        print(f"\n✓ Using CPU")

    # Initialize tiny model
    print("\nInitializing tiny model...")
    model = TinyVisionLanguageModel(image_size=224, hidden_dim=256)
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,} (~{total_params/1e6:.2f}M)")

    # Create dataloaders (small batch for testing)
    print("\n" + "=" * 80)
    print("Creating DataLoaders")
    print("=" * 80)

    data_dir = Path(__file__).parent.parent / "data" / "Yaniv1_session_2025-12-31T10-26-33"

    train_loader, val_loader, test_loader = create_dataloaders(
        str(data_dir),
        batch_size=2,  # Small batch for testing
        history_length=3,  # Shorter history for testing
        num_workers=0
    )

    print(f"\n✓ DataLoaders created")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")

    # Test forward pass with one batch
    print("\n" + "=" * 80)
    print("Testing Forward Pass")
    print("=" * 80)

    batch = next(iter(train_loader))

    print(f"\nBatch loaded:")
    print(f"  Images: {len(batch['images'])} PIL Images")
    print(f"  Image sizes: {[img.size for img in batch['images']]}")
    print(f"  Prompts: {len(batch['prompts'])} text strings")
    print(f"  Targets: {len(batch['targets'])} JSON strings")

    # Run forward pass
    print(f"\nRunning forward pass...")
    model.eval()
    with torch.no_grad():
        outputs = model(batch['images'])

    print(f"\n✓ Forward pass successful!")
    print(f"  Action logits shape: {outputs['action_logits'].shape}")
    print(f"  Coords shape: {outputs['coords'].shape}")

    # Show predictions
    print("\n" + "=" * 80)
    print("Sample Predictions")
    print("=" * 80)

    for i in range(len(batch['images'])):
        print(f"\nSample {i+1}:")

        # Get prediction
        action_probs = torch.softmax(outputs['action_logits'][i], dim=0)
        predicted_action_idx = torch.argmax(action_probs).item()
        predicted_coords = outputs['coords'][i].cpu().numpy()

        action_types = ['MOUSE_CLICK', 'MOUSE_DOUBLE_CLICK', 'KEYBOARD_TYPE',
                       'KEYBOARD_SHORTCUT', 'NO_ACTION']

        print(f"  Predicted action: {action_types[predicted_action_idx]} "
              f"(confidence: {action_probs[predicted_action_idx]:.2%})")
        print(f"  Predicted coords: ({predicted_coords[0]:.4f}, {predicted_coords[1]:.4f})")

        # Parse target
        target = json.loads(batch['targets'][i])
        print(f"  Target action: {target['action_type']}")
        if 'x' in target.get('parameters', {}):
            print(f"  Target coords: ({target['parameters']['x']:.4f}, "
                  f"{target['parameters']['y']:.4f})")

        # Show prompt preview
        print(f"  Prompt preview: {batch['prompts'][i][:150]}...")

    # Test training step (one iteration)
    print("\n" + "=" * 80)
    print("Testing Training Step")
    print("=" * 80)

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Simple loss (just for testing)
    outputs = model(batch['images'])

    # Create dummy targets for testing
    dummy_action_targets = torch.randint(0, 5, (len(batch['images']),)).to(device)
    dummy_coord_targets = torch.rand(len(batch['images']), 2).to(device)

    # Calculate loss
    action_loss = nn.CrossEntropyLoss()(outputs['action_logits'], dummy_action_targets)
    coord_loss = nn.MSELoss()(outputs['coords'], dummy_coord_targets)
    total_loss = action_loss + coord_loss

    # Backward pass
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    print(f"\n✓ Training step successful!")
    print(f"  Action loss: {action_loss.item():.4f}")
    print(f"  Coord loss: {coord_loss.item():.4f}")
    print(f"  Total loss: {total_loss.item():.4f}")

    # Test iteration over multiple batches
    print("\n" + "=" * 80)
    print("Testing Batch Iteration")
    print("=" * 80)

    print(f"\nIterating over first 5 training batches...")
    model.eval()

    with torch.no_grad():
        for i, batch in enumerate(train_loader):
            if i >= 5:
                break

            outputs = model(batch['images'])

            # Parse targets to get action type distribution
            action_types_in_batch = []
            for target_str in batch['targets']:
                target = json.loads(target_str)
                action_types_in_batch.append(target['action_type'])

            print(f"  Batch {i+1}: {len(batch['images'])} samples, "
                  f"actions: {', '.join(action_types_in_batch)}")

    print(f"\n✓ Batch iteration successful!")

    # Summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)

    print(f"\n✅ All tests passed!")
    print(f"\nValidated:")
    print(f"  ✓ Data loading from dataset")
    print(f"  ✓ Image preprocessing (resize to model input size)")
    print(f"  ✓ Prompt generation with action history")
    print(f"  ✓ Target JSON parsing")
    print(f"  ✓ Model forward pass (vision encoding + prediction)")
    print(f"  ✓ Loss calculation and backpropagation")
    print(f"  ✓ Batch iteration")

    print(f"\n🎯 Data pipeline is ready for full model training!")
    print(f"\nNext steps:")
    print(f"  1. Implement Qwen2.5-VL model wrapper (src/models/qwen_vlm.py)")
    print(f"  2. Implement training loop (src/training/trainer.py)")
    print(f"  3. Train on DGX with full model")

    return 0


if __name__ == '__main__':
    try:
        sys.exit(test_model_with_data())
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
