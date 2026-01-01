# Minimal Model Test Guide
*Created: 2026-01-01*

## Overview

The minimal model test (`scripts/test_minimal_model.py`) validates the entire training pipeline using a tiny vision-language model that can run on your M1 Mac.

**Purpose**: Ensure data loading, preprocessing, and model training flow works correctly before implementing the full Qwen2.5-VL-7B model.

---

## Why This Test?

Before implementing a 7B parameter model and moving to DGX:
1. ✅ Validate data pipeline works end-to-end
2. ✅ Test on local hardware (M1 Mac with MPS)
3. ✅ Catch integration issues early
4. ✅ Verify batch processing and training loop
5. ✅ Ensure prompts and targets are correctly formatted

---

## What It Tests

### 1. Data Loading
- ✅ Loads events from Yaniv session
- ✅ Creates train/val/test splits
- ✅ Builds PyTorch DataLoaders with batching

### 2. Image Processing
- ✅ PIL Images are loaded correctly
- ✅ Images are resized (896x896 → 224x224 for tiny model)
- ✅ Tensor conversion and normalization works

### 3. Prompt & Target Formatting
- ✅ Prompts include action history
- ✅ Prompts include window context
- ✅ Targets are valid JSON strings
- ✅ Action types are correctly parsed

### 4. Model Architecture
The test uses a simple CNN-based model:
```
Input: PIL Image (224x224)
  ↓
Vision Encoder (CNN)
  - Conv2d(3→32) + ReLU
  - Conv2d(32→64) + ReLU
  - AdaptiveAvgPool
  - Linear(64→256)
  ↓
Features (256-dim)
  ↓
├─> Action Classifier (5 classes)
└─> Coordinate Regressor (x, y)
```

**Total parameters**: ~200K (vs 7B for Qwen2.5-VL)

### 5. Training Loop
- ✅ Forward pass works
- ✅ Loss calculation (action CE + coord MSE)
- ✅ Backward pass and gradient computation
- ✅ Optimizer step completes
- ✅ Batch iteration over multiple batches

---

## Running the Test

```bash
# Activate environment
conda activate computer-use

# Run the test
python scripts/test_minimal_model.py
```

**Expected runtime**: ~30 seconds on M1 Mac

---

## Expected Output

The test will show:

### 1. Device Selection
```
✓ Using MPS (Apple Silicon GPU)
```

### 2. Model Info
```
Model parameters: 213,125 (~0.21M)
```

### 3. DataLoader Creation
```
DataLoader sizes:
  Train batches: 248
  Val batches: 31
  Test batches: 31
```

### 4. Forward Pass
```
✓ Forward pass successful!
  Action logits shape: torch.Size([2, 5])
  Coords shape: torch.Size([2, 2])
```

### 5. Sample Predictions
```
Sample 1:
  Predicted action: MOUSE_CLICK (confidence: 35.21%)
  Predicted coords: (0.4523, 0.6102)
  Target action: MOUSE_CLICK
  Target coords: (0.2780, 0.5090)
  Prompt preview: You are a computer use agent...
```

### 6. Training Step
```
✓ Training step successful!
  Action loss: 1.6094
  Coord loss: 0.0823
  Total loss: 1.6917
```

### 7. Batch Iteration
```
Iterating over first 5 training batches...
  Batch 1: 2 samples, actions: KEYBOARD_TYPE, MOUSE_CLICK
  Batch 2: 2 samples, actions: KEYBOARD_SHORTCUT, MOUSE_CLICK
  ...
```

---

## What This Validates

### ✅ Confirmed Working
1. **Event parsing**: All 620 events parsed correctly
2. **Coordinate normalization**: Multi-monitor handling works
3. **Image loading**: PIL Images loaded and resized
4. **Prompt generation**: Action history formatted correctly
5. **Target parsing**: JSON targets are valid
6. **Batch collation**: Custom collate_fn works
7. **Model forward**: Vision encoding + prediction heads work
8. **Loss computation**: Both classification and regression losses work
9. **Backpropagation**: Gradients flow correctly
10. **Device handling**: MPS/CUDA/CPU selection works

### 🔧 Not Yet Implemented
1. **Full VLM model**: Using tiny CNN, not Qwen2.5-VL
2. **Text processing**: Not using language model for prompts yet
3. **Proper loss function**: Using simple CE + MSE, not hybrid loss
4. **Training loop**: Just one step, not full training
5. **Evaluation metrics**: Not computing accuracy/MAE yet

---

## Common Issues & Solutions

### Issue: "MPS backend not available"
**Solution**: MPS requires macOS 12.3+. Test will fallback to CPU automatically.

### Issue: "Out of memory"
**Solution**: Reduce batch size in `create_dataloaders()` call (line ~89)

### Issue: "Images not found"
**Solution**: Verify data symlink exists: `ls -l data/`

### Issue: "Import errors"
**Solution**:
```bash
cd /Users/roee/src/train/my
conda activate computer-use
python scripts/test_minimal_model.py
```

---

## Next Steps After This Test Passes

Once the minimal model test passes, you're ready to implement the full model:

### 1. Implement Qwen2.5-VL Wrapper (`src/models/qwen_vlm.py`)
```python
class Qwen2VLForComputerUse:
    def __init__(self):
        # Load Qwen2.5-VL-7B-Instruct
        # Configure LoRA adapters
        # Setup image processor

    def forward(self, images, prompts):
        # Process images with Qwen2.5-VL processor
        # Generate predictions
        # Return action logits + coords
```

### 2. Implement Training Loop (`src/training/trainer.py`)
```python
class Trainer:
    def train_epoch(self):
        for batch in train_loader:
            # Forward pass with Qwen2.5-VL
            # Compute hybrid loss
            # Backward pass
            # Log metrics to W&B
```

### 3. Create Training Script (`scripts/train.py`)
```python
# Load config
# Create dataloaders (like in minimal test)
# Initialize Qwen2.5-VL model
# Run training loop
# Save checkpoints
```

### 4. Move to DGX
```bash
# Transfer code and data
rsync -avz /Users/roee/src/train/my/ dgx:/workspace/computer-use-training/

# On DGX
conda activate computer-use
python scripts/train.py --config config/dgx_config.yaml
```

---

## Differences from Full Model

| Aspect | Minimal Model | Qwen2.5-VL-7B |
|--------|--------------|---------------|
| Parameters | ~200K | ~7B |
| Image size | 224x224 | 896x896 |
| Vision encoder | Simple CNN | Vision Transformer |
| Text processing | None | Qwen2.5 Language Model |
| Output | Logits + coords | Generated JSON text |
| Training | CPU/MPS | DGX with GB10 GPU |
| Memory | ~100 MB | ~40-50 GB |
| Speed | ~10 samples/sec | ~0.5-1 samples/sec |

---

## Success Criteria

The test is successful if:
- ✅ All sections print "✓" (checkmark)
- ✅ No errors or exceptions
- ✅ Forward pass completes
- ✅ Training step completes
- ✅ Batch iteration works
- ✅ Final summary shows "All tests passed!"

If all criteria are met, your data pipeline is **production-ready** for full model training!

---

## Troubleshooting Checklist

Before running:
- [ ] Conda environment activated (`conda activate computer-use`)
- [ ] Working directory is project root (`/Users/roee/src/train/my`)
- [ ] Data symlink exists (`ls data/Yaniv1_session_2025-12-31T10-26-33`)
- [ ] PyTorch installed (`python -c "import torch; print(torch.__version__)"`)

If test fails:
1. Check error message carefully
2. Verify previous tests pass (`test_parser.py`, `test_dataset.py`)
3. Check data directory is accessible
4. Ensure sufficient memory (test uses ~500 MB)
5. Try reducing batch size if OOM

---

## Interpreting Results

**Good signs**:
- Model uses MPS (Apple Silicon GPU)
- All batches load successfully
- Predictions have reasonable values (coords in [0, 1])
- Loss decreases after optimizer step

**Expected behavior**:
- Random predictions (model is not trained)
- Low confidence on action types (~20% each)
- Coords around 0.5 (random initialization)
- Loss values ~1-2 (untrained model)

**Red flags**:
- NaN losses (check data normalization)
- All predictions identical (check model initialization)
- Crashes on batch loading (check data path)
- Very high memory usage (reduce batch size)

---

## File Reference

**Test script**: `scripts/test_minimal_model.py`
**Model class**: `TinyVisionLanguageModel` (in test script)
**Dependencies**: PyTorch, PIL, json (all in environment.yml)
**Data**: Uses same data pipeline as full training

---

## Contact / Issues

If the test fails or behaves unexpectedly:
1. Check `PROGRESS.md` for known issues
2. Review error traceback carefully
3. Verify all previous tests pass
4. Try with smaller batch size

---

**Last updated**: 2026-01-01
