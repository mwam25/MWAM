# MWAM Master

MWAM is the official experimental codebase for the paper *Inhibiting Watermark Removal with Transferable Adversarial Perturbations*. It contains attack and evaluation scripts, the target models, and integrated attack methods, etc.

---

## Directory Structure

```
├── evaluate.py          # evaluation script
├── attack.py            # attack script
├── get_data.py          # data preprocessing
├── model/
│   └── WDNet/
│       ├── WDNet.py     # WDNet core network
│       ├── WDNet_WV.py  # integrated attack methods
│       ├── unet_parts.py
│       └── vgg.py
└── utils.py             # common utilities
```

---

## Environment Requirements

- Python ≥ 3.9 (validated on 3.9 – 3.11)
- All dependencies are specified in `pyproject.toml` and can be installed with **pip/uv**.

```bash
# Create an isolated virtual environment (conda / venv recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows use .venv\Scripts\activate

# Using uv (fast & reproducible)
uv pip install .[dev]
```
