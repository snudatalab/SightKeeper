# SightKeeper: Accurate Reduction of Late-Stage Object Hallucination in Large Vision-Language Models without Training

This is a PyTorch implementation of **"SightKeeper: Mitigating Object Hallucination in Large Vision-Language Models via Image-Grounded Guidance"**.

![SightKeeper overview](images/overview.png)

## Prerequisites

Our implementation is based on PyTorch, Transformers, and LLaVA.

- Python 3.8+
- PyTorch 2.0+
- transformers 4.30+
- CUDA 11.0+ (for GPU acceleration)

We include `requirements.txt` which contains all the packages used for the experiment.

## Installation

Install the required packages with the following commands:

```bash
# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt

# Install SightKeeper package
pip install -e .
```

## Data Preparation

### COCO Images

**Note**: The `data/` directory is excluded from the repository (see `.gitignore`). You need to download COCO 2014 validation images separately.

1. Download COCO 2014 val images from [COCO dataset](https://cocodataset.org/)
2. Place images in: `./data/coco/val2014/`
3. Guidance images will be created in: `./data/coco/val2014_gradient_30/`
   - Naming convention: If original is `COCO_val2014_000000123456.jpg`,
     guidance should be `COCO_val2014_000000123456_partial_bg_gradient.jpg`

### Create Guidance Images

```bash
python src/scripts/create_guidance_images.py \
  --input-dir ./data/coco/val2014 \
  --output-dir ./data/coco/val2014_gradient_30 \
  --method gradient \
  --bg-preserve-ratio 0.3
```

## Usage

### Baseline (No Guidance)

Run pure LLaVA baseline without guidance:

```bash
bash src/scripts/eval_baseline.sh
```

### SightKeeper Method

Run LLaVA with SightKeeper guidance method:

```bash
bash src/scripts/eval_llava2.sh
```

### Custom Hyperparameters

To run with different hyperparameters, modify the environment variables:

```bash
LOGISTIC_T0=40 LOGISTIC_K=0.2 MIX_R=0.6 bash src/scripts/eval_llava2.sh
```

## Project Structure

```
SightKeeper_/
├── images/
│   └── overview.png
├── requirements.txt                 # Python dependencies
├── setup.py                         # Package installation
└── src/
    ├── sightkeeper/
    │   ├── generate_llava2.py           # Main generation code
    │   └── utils/
    │       ├── utils_guidance_dynamic.py # SightKeeper method implementation
    │       ├── utils_dataset.py
    │       ├── utils_model.py
    │       ├── llava_compat.py          # LLaVA compatibility utilities
    │       └── utils.py
    ├── scripts/
    │   ├── eval_baseline.sh             # Baseline evaluation
    │   ├── eval_llava2.sh               # SightKeeper evaluation
    │   └── create_guidance_images.py    # Create guidance images
    └── eval/
        ├── eval_chair.py                # CHAIR metric evaluation
        ├── format.py
        └── utils.py
```

## Hyperparameters

Default values used in `src/scripts/eval_llava2.sh`:

- `LOGISTIC_T0`: Logistic schedule midpoint (default: **35**)
- `LOGISTIC_K`: Logistic schedule steepness (default: **0.3**)
- `MIX_R`: Initial guidance weight (default: **0.7**)
  - Higher r increases guidance influence

Note: `src/SightKeeper/generate_llava2.py` has different defaults (T0=40, K=0.1, R=0.5) for standalone use.

## Code Description

This repository is built upon [LLaVA](https://github.com/haotian-liu/LLaVA) (Large Language and Vision Assistant). We extend LLaVA's generation process with our dynamic guidance logits processor.

