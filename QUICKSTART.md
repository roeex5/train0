# Quick Start Guide
*Created: 2026-01-01*

## Setup (One-time)

```bash
# Navigate to project
cd /Users/roee/src/train/my

# Create conda environment
conda env create -f environment.yml

# Activate environment
conda activate computer-use

# Install package with all dependencies (recommended for training)
pip install -e ".[all]"

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
```

---

## Test the Data Pipeline

```bash
# Activate environment
conda activate computer-use

# Test 1: Event parser (validates coordinate normalization)
python scripts/test_parser.py

# Test 2: PyTorch dataset (validates batching)
python scripts/test_dataset.py

# Test 3: Prepare data with statistics
python scripts/prepare_data.py --data_dir data/Yaniv1_session_2025-12-31T10-26-33

# Test 4: Complete pipeline with minimal model (M1 Mac compatible!)
python scripts/test_minimal_model.py
```

**Expected output**: All tests should pass with detailed statistics about the 620 events.

**Test 4** runs a tiny vision-language model (~0.2M params) through the entire pipeline to validate:
- Data loading works correctly
- Images are preprocessed properly
- Model can process batches
- Forward/backward passes work
- Uses MPS (Apple Silicon GPU) if available

---

## Understanding the Data Pipeline

### 1. Event Parsing
```python
from src.data.parser import EventParser

parser = EventParser('data/Yaniv1_session_2025-12-31T10-26-33')
events = parser.parse_all_events()  # Returns 620 ParsedEvent objects

# Each event contains:
# - action.action_type: MOUSE_CLICK, KEYBOARD_TYPE, KEYBOARD_SHORTCUT
# - action.x_norm, y_norm: Normalized [0,1] coordinates (for mouse)
# - action.text or shortcut: For keyboard actions
# - action.window_context: App name, URL, title
```

### 2. Creating Dataset
```python
from src.data.dataset import create_dataloaders

# One-line dataloader creation
train_loader, val_loader, test_loader = create_dataloaders(
    data_dir='data/Yaniv1_session_2025-12-31T10-26-33',
    batch_size=4,
    history_length=5,  # Include 5 previous actions
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1
)

# Iterate over batches
for batch in train_loader:
    images = batch['images']      # List of PIL Images (896x896)
    prompts = batch['prompts']    # Text prompts with action history
    targets = batch['targets']    # JSON action strings
    metadata = batch['metadata']  # Timestamp, session_id, etc.
    break
```

### 3. Batch Structure

**Batch keys**:
- `images`: List of PIL Images (to be processed by model's image processor)
- `prompts`: List of text strings with action history
- `targets`: List of JSON strings representing the target action
- `metadata`: List of dicts with timestamp, action_type, etc.

**Example prompt**:
```
You are a computer use agent. Based on the screenshot and recent actions, predict the next action.

Current application: Google Chrome
URL: https://www.youtube.com/watch?v=xz0-brt56L8

Recent actions:
1. [16s ago] KEYBOARD_SHORTCUT: Cmd-Key.tab
2. [5s ago] MOUSE_CLICK at (0.278, 0.509)

Current screenshot: [IMAGE]

What action should be taken next? Respond in JSON format.
```

**Example target**:
```json
{"action_type": "MOUSE_CLICK", "parameters": {"x": 0.2780, "y": 0.5090, "button": "left"}}
```

---

## Dataset Statistics

**Yaniv Session (data/Yaniv1_session_2025-12-31T10-26-33)**:
- **Total events**: 620
- **Duration**: 2.75 hours
- **Screenshots**: 3840x2160 (resized to 896x896)
- **Event spacing**: ~16 seconds average

**Splits (80/10/10)**:
- Train: 496 events
- Val: 62 events
- Test: 62 events

**Action types**:
- MOUSE_CLICK: ~35%
- KEYBOARD_TYPE: ~45%
- KEYBOARD_SHORTCUT: ~20%

---

## Next Steps: Training (Phase 2)

### Files to implement:
1. `src/models/qwen_vlm.py` - Qwen2.5-VL model wrapper
2. `src/training/trainer.py` - Training loop
3. `src/training/loss.py` - Hybrid loss function
4. `scripts/train.py` - Training script
5. `config/dgx_config.yaml` - Training configuration

### Training workflow:
```bash
# On DGX machine
conda activate computer-use

# Train model
python scripts/train.py --config config/dgx_config.yaml

# Monitor with W&B
wandb login
```

---

## Project Structure

```
.
├── src/                         # Source code
│   ├── data/                   # ✅ Data pipeline (COMPLETE)
│   │   ├── parser.py           # Event JSON parsing
│   │   ├── image_preprocessing.py
│   │   ├── sequence_builder.py
│   │   └── dataset.py          # PyTorch Dataset
│   ├── utils/                  # ✅ Utilities (COMPLETE)
│   │   └── coordinate_utils.py
│   ├── models/                 # 🔨 TODO: Model wrapper
│   ├── training/               # 🔨 TODO: Training loop
│   └── evaluation/             # 🔨 TODO: Metrics
├── scripts/                    # Executable scripts
│   ├── test_parser.py         # ✅ Parser test
│   ├── test_dataset.py        # ✅ Dataset test
│   ├── prepare_data.py        # ✅ Data preparation
│   └── train.py               # 🔨 TODO: Training
├── tests/                      # ✅ Unit tests
├── config/                     # 🔨 TODO: Configs
├── setup.py                    # ✅ Package configuration (pip install -e .)
├── environment.yml             # ✅ Conda environment
└── README.md                   # ✅ Documentation
```

**Legend**: ✅ Complete | 🔨 TODO

---

## Common Commands

```bash
# Run all tests
pytest tests/ -v

# Test parser
python scripts/test_parser.py

# Test dataset
python scripts/test_dataset.py

# Prepare data with splits
python scripts/prepare_data.py --save_splits

# Check GPU (on DGX)
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Troubleshooting

### Import errors
```bash
# Make sure you're in the project root
cd /Users/roee/src/train/my

# Activate conda environment
conda activate computer-use
```

### Dataset loading slow
- Use `num_workers=4` in dataloaders (on machines with multiple cores)
- Consider using `CachedDataset` for repeated epochs

### Coordinate normalization issues
- Check `tests/test_coordinates.py` passes
- Multi-monitor coords should be in [0, 1] range after normalization
- See `scripts/test_parser.py` for validation

---

## Documentation

- **README.md** - Project overview and setup
- **PROGRESS.md** - Detailed progress and design decisions
- **QUICKSTART.md** - This file
- **Plan file** - Implementation plan at `~/.claude/plans/linear-fluttering-emerson.md`

---

## Questions?

Check the following files:
- Data pipeline: `src/data/README.md` (if exists) or source code comments
- Coordinate utils: `src/utils/coordinate_utils.py` (well documented)
- Tests: `tests/test_coordinates.py` for usage examples
