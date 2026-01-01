# Training Guide: Computer Use Agent
*Created: 2026-01-01*

## Overview

Complete guide for training the Qwen2.5-VL-7B model on the Yaniv session dataset using your DGX machines.

---

## Prerequisites

✅ **Completed**:
- Data pipeline implemented and tested
- Minimal model test passed on M1 Mac
- Model wrapper, loss function, and trainer implemented

🔧 **Ready to train**:
- DGX Spark machine with GB10 GPU (128GB shared memory)
- Yaniv session data (620 events, 231 MB)

---

## Quick Start

### On DGX Machine

```bash
# 1. Transfer code and data
rsync -avz /Users/roee/src/train/my/ dgx:/workspace/computer-use-training/
rsync -avz /Users/roee/data/Yaniv1_session_2025-12-31T10-26-33/ dgx:/data/computer-use/yaniv_session/

# 2. SSH to DGX
ssh dgx
cd /workspace/computer-use-training

# 3. Create environment and install dependencies
conda env create -f environment.yml
conda activate computer-use
pip install -e ".[all]"  # Install all dependencies for training

# 4. Verify GPU
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"

# 5. Start training
python scripts/train.py --config config/dgx_config.yaml
```

**Expected runtime**: ~50-75 minutes for 10 epochs

---

## Configuration

The training configuration is in `config/dgx_config.yaml`:

### Model Settings
```yaml
model:
  name: "Qwen/Qwen2.5-VL-7B-Instruct"
  use_lora: true
  lora_r: 32
  lora_alpha: 64
```

### Training Hyperparameters
```yaml
training:
  num_epochs: 10
  batch_size: 4
  gradient_accumulation_steps: 8  # Effective batch = 32
  learning_rate: 2.0e-5
  bf16: true
```

### Data Configuration
```yaml
data:
  data_dir: "/data/computer-use/yaniv_session"
  history_length: 5
  target_image_size: [896, 896]
  train_ratio: 0.8  # 496 events
  val_ratio: 0.1    # 62 events
  test_ratio: 0.1   # 62 events
```

---

## Training Process

### 1. Data Loading
The script will:
- Parse all 620 events from Yaniv session
- Create train/val/test splits (80/10/10)
- Build DataLoaders with batching
- Report: "✓ DataLoaders created"

### 2. Model Initialization
The script will:
- Load Qwen2.5-VL-7B-Instruct
- Apply LoRA adapters (r=32, alpha=64)
- Print trainable parameters (~2-3% of total)
- Report: "✓ Model loaded successfully"

### 3. Training Loop
For each epoch:
- Train on 496 samples (248 batches with batch_size=2, grad_accum=8)
- Validate on 62 samples
- Save checkpoints
- Log metrics to W&B (if enabled)

Expected output:
```
Epoch 0 - Train Loss: 1.8234
Epoch 0 - Val Loss: 1.7456
✓ Saved best model (val_loss: 1.7456)

Epoch 1 - Train Loss: 1.6012
Epoch 1 - Val Loss: 1.5834
✓ Saved best model (val_loss: 1.5834)
...
```

### 4. Checkpointing
Saves:
- `checkpoints/best_model_epochN/` - Best model by validation loss
- `checkpoints/checkpoint_epochN/` - Regular checkpoints
- `checkpoints/final_model/` - Final model after training

---

## Memory Requirements

### GPU Memory (GB10 - 128GB shared)
```
Model (bf16):              ~14 GB
LoRA adapters:             ~0.5 GB
Activations (batch=4):     ~8-12 GB
Gradients + optimizer:     ~15-20 GB
--------------------------------
Total:                     ~40-50 GB
```

**Comfortable fit** for GB10 with 128GB shared memory.

### CPU RAM
```
Dataset in memory:         ~1.5 GB
Other overhead:            ~2-3 GB
--------------------------------
Total:                     ~4-5 GB
```

---

## Monitoring Training

### Weights & Biases (Recommended)
```bash
# Before training
wandb login

# Training will automatically log to W&B
# Project: computer-use-agent
# Run name: qwen2.5-vl-7b-yaniv-baseline
```

Metrics logged:
- `train/loss` - Training loss per step
- `train/learning_rate` - Learning rate schedule
- `val/loss` - Validation loss per epoch
- `val/action_accuracy` - Action type accuracy
- `val/coord_mae` - Coordinate mean absolute error

### TensorBoard (Alternative)
```bash
# Training logs to logs/
tensorboard --logdir logs/
```

### Console Output
Real-time progress bars show:
- Current loss
- Learning rate
- Samples/second
- ETA for epoch completion

---

## Expected Results

### Baseline Performance (10 epochs)
Based on plan estimates:
- **Action type accuracy**: 65-75%
- **Mouse coordinate MAE**: 150-250 pixels (denormalized to 4K)
- **Keyboard text accuracy**: 40-60%

### Loss Trajectory
```
Epoch 0: Loss ~2.0 (random initialization)
Epoch 5: Loss ~1.2-1.5 (learning patterns)
Epoch 10: Loss ~0.8-1.2 (converged)
```

### Validation Metrics
Track improvement over epochs:
- Decreasing loss
- Increasing action accuracy
- Decreasing coordinate error

---

## Troubleshooting

### Out of Memory
```
RuntimeError: CUDA out of memory
```

**Solution**: Reduce batch size in `config/dgx_config.yaml`:
```yaml
training:
  batch_size: 2  # Instead of 4
  gradient_accumulation_steps: 16  # To maintain effective batch=32
```

### Slow Data Loading
```
DataLoader workers are slow
```

**Solution**: Adjust num_workers:
```yaml
data:
  num_workers: 4  # Reduce from 8
```

### Model Download Fails
```
Cannot download Qwen2.5-VL-7B-Instruct
```

**Solution**: Pre-download model:
```bash
python -c "from transformers import Qwen2VLForConditionalGeneration; \
           Qwen2VLForConditionalGeneration.from_pretrained('Qwen/Qwen2.5-VL-7B-Instruct')"
```

### Loss is NaN
```
Epoch 0 - Train Loss: nan
```

**Solution**:
1. Check learning rate (try 1e-5 instead of 2e-5)
2. Enable gradient clipping (already set to 1.0)
3. Check for corrupted data samples

---

## Resuming Training

To resume from a checkpoint:
```bash
python scripts/train.py \
  --config config/dgx_config.yaml \
  --resume checkpoints/checkpoint_epoch5
```

This will:
- Load model weights
- Restore optimizer state
- Continue from saved epoch

---

## Local Testing (Before DGX)

Test on your Mac with minimal setup:
```bash
conda activate computer-use

# Local mode: small batch, no wandb
python scripts/train.py \
  --config config/dgx_config.yaml \
  --local
```

This runs with:
- Batch size: 2
- Gradient accumulation: 2
- No W&B logging
- Uses MPS (Apple Silicon) or CPU

**Purpose**: Validate training script works before moving to DGX.

**Note**: Training on Mac will be very slow due to small batch size and limited memory.

---

## After Training

### 1. Evaluate on Test Set
```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/best_model_epoch9 \
  --split test
```

### 2. Generate Predictions
```bash
python scripts/visualize_predictions.py \
  --checkpoint checkpoints/best_model_epoch9 \
  --num_samples 20
```

### 3. Error Analysis
```bash
jupyter notebook notebooks/03_error_analysis.ipynb
```

### 4. Next Steps
- Tune hyperparameters (learning rate, LoRA rank)
- Scale to Hugging Face dataset (3,167 tasks)
- Implement reinforcement fine-tuning (RFT)
- Test on VM environment for live evaluation

---

## Advanced Configuration

### Increase Model Capacity
```yaml
model:
  lora_r: 64  # Increase from 32
  lora_alpha: 128
```

### Add IoU Loss for Coordinates
```yaml
loss:
  use_iou_loss: true  # Better coordinate accuracy
```

### Multi-Resolution Training
```yaml
data:
  target_image_size: [1024, 1024]  # Higher resolution
```

---

## File Reference

**Training script**: `scripts/train.py`
**Config**: `config/dgx_config.yaml`
**Model wrapper**: `src/models/qwen_vlm.py`
**Trainer**: `src/training/trainer.py`
**Loss**: `src/training/loss.py`
**Dataset**: `src/data/dataset.py`

---

## Getting Help

### Check logs
```bash
tail -f logs/train_*.log
```

### Test components
```bash
# Test parser
python scripts/test_parser.py

# Test dataset
python scripts/test_dataset.py

# Test minimal model
python scripts/test_minimal_model.py
```

### Debug mode
Add to training script:
```python
torch.autograd.set_detect_anomaly(True)
```

---

## Timeline Estimate

| Task | Time | Status |
|------|------|--------|
| Data transfer to DGX | 5 min | ⏳ Pending |
| Environment setup | 10 min | ⏳ Pending |
| Model download | 10 min | ⏳ Pending |
| Training (10 epochs) | 50-75 min | ⏳ Pending |
| Evaluation | 10 min | ⏳ Pending |
| **Total** | **~1.5-2 hours** | |

---

## Success Criteria

Training is successful if:
- ✅ All epochs complete without errors
- ✅ Validation loss decreases over epochs
- ✅ Action accuracy > 60% by epoch 10
- ✅ No NaN losses or gradient explosions
- ✅ Checkpoints saved correctly

---

**Last updated**: 2026-01-01
**Ready to train**: YES ✅
