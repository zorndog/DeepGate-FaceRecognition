# DeepGate-FaceRec

**Face Recognition & Smart Access Gate via Deep Embedding Learning**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/package%20manager-uv-8A2BE2.svg)](https://docs.astral.sh/uv/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Overview

**DeepGate-FaceRec** is a PyTorch-based face recognition and verification system built on deep metric learning. Rather than relying on traditional closed-set softmax classification (which fails on unseen identities), the model learns a continuous embedding function $f_\theta(\mathbf{x}) \in \mathbb{R}^d$ on an $L_2$-normalized hypersphere where images of the same person cluster closely together and different identities are pushed apart by a margin $\alpha$.

The learned embeddings power an automated **Smart Access Gate** simulation capable of open-set 1:N identity enrollment, verification, and configurable security threshold sweeps (FAR/FRR/TAR).

### Key Features
* **Embedding Architecture (`src/models.py`):** Pretrained vision backbone (ResNet/MobileNet) adapted with an embedding projection head and $L_2$ hypersphere normalization.
* **Identity Batch Sampling (`src/data.py`):** Custom $P \times K$ batch sampler that samples $P$ distinct identities with $K$ images each for informative in-batch comparisons.
* **Online Triplet Mining (`src/mining.py`):** Pairwise distance matrices, PK masks, and batch-hard / semi-hard negative mining strategies.
* **Custom Triplet Margin Loss (`src/losses.py`):** Vectorized implementation using squared Euclidean distance:
  $$\mathcal{L}(a, p, n) = \max\left(0, \Vert{}\mathbf{z}_a - \mathbf{z}_p\Vert{}_2^2 - \Vert{}\mathbf{z}_a - \mathbf{z}_n\Vert{}_2^2 + \alpha\right)$$
* **Training & Evaluation (`src/trainer.py`, `src/metrics.py`):** Training loop with differential learning rates, checkpointing, 1:1 verification pair sampling, ROC-AUC, and Equal Error Rate (EER) calculation.
* **Smart Access Gate (`src/gate.py`):** Gallery enrollment, open-set 1:N verification, and FAR/TAR threshold calibration.

---

## Repository Structure

```text
deepgate-facerec/
├── .github/
│   └── workflows/
│       ├── ci.yml                     # Automated linting, formatting, and type checking
│       └── tests.yml                  # Automated pytest suite execution
├── .pre-commit-config.yaml            # Local Git hooks (ruff, trailing-whitespace, YAML checks)
├── pyproject.toml                     # Build configuration, dependencies, and tool settings
├── README.md                          # Project overview, setup, and usage guide
├── scripts/
│   └── download_data.py               # Dataset download and train/val/test split script
├── data/
│   ├── README.md                      # Dataset overview
│   └── split/                         # Disjoint identity splits (extracted by download_data.py)
│       ├── train/
│       ├── val/
│       └── test/
├── docs/
│   └── report/                        # LaTeX technical report and bibliography
│       ├── README.md
│       ├── deepgate_report.sty
│       ├── main.tex
│       └── references.bib
├── src/
│   ├── __init__.py                    # Top-level package exports
│   ├── data.py                        # Image transforms, identity mapping, and PKBatchSampler
│   ├── models.py                      # Pretrained backbone + L2-normalized projection head
│   ├── losses.py                      # TripletMarginLoss using squared Euclidean distance
│   ├── mining.py                      # Pairwise distance matrix, PK masks, and semi-hard mining
│   ├── trainer.py                     # MetricTrainer loop, differential LRs, and checkpointing
│   ├── metrics.py                     # 1:1 verification pair sampling, ROC-AUC, and EER
│   └── gate.py                        # SmartGate 1:N enrollment, verification, and threshold sweeps
├── notebooks/
│   ├── 01_eda.ipynb                   # Exploratory Data Analysis
│   ├── 02_model_training.ipynb        # Model training, learning curves, and t-SNE comparison
│   └── 03_smart_gate_demo.ipynb       # SmartGate enrollment, FAR/TAR calibration, and probe demos
└── tests/                             # Unit tests
```

---

## Getting Started

### Prerequisites
This project uses [`uv`](https://docs.astral.sh/uv/) for fast, reproducible environment and dependency management. Install it via the official script:

```bash
# macOS / Linux
curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm [https://astral.sh/uv/install.ps1](https://astral.sh/uv/install.ps1) | iex"
```

### Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/zorndog/DeepGate---FaceRecognition.git](https://github.com/zorndog/DeepGate---FaceRecognition.git)
   cd DeepGate---FaceRecognition
   ```

2. **Sync the virtual environment and dependencies:** *(uses ~6 GB of disk space)*
   ```bash
   uv sync --all-extras --group dev
   ```

3. **Download and prepare the face dataset:**
   ```bash
   uv run python scripts/download_data.py
   ```

4. *(Optional)* **Install Git pre-commit hooks:**
   ```bash
   uv run pre-commit install --install-hooks
   ```

---

## Usage & Command Reference

All commands are run through `uv run` to use the isolated virtual environment automatically:

| Task | Command | Description |
|---|---|---|
| **Start Notebooks** | `uv run jupyter lab` | Launches JupyterLab to run EDA, training, and SmartGate demos |
| **Run All Unit Tests** | `uv run pytest` | Runs the full test suite with verbose reporting |
| **Test Specific Module** | `uv run pytest tests/test_loss.py` | Runs tests for the Triplet Loss module |
| **Check Test Coverage** | `uv run pytest --cov=src` | Computes test coverage across `src/` |
| **Lint Code** | `uv run ruff check .` | Checks for linting and code style issues |
| **Auto-fix Lint** | `uv run ruff check . --fix` | Automatically fixes safe linting errors |
| **Format Code** | `uv run ruff format .` | Formats code (96-character line length) |
| **Type Check** | `uv run mypy src/` | Runs static type validation |
| **Run Pre-Commit** | `uv run pre-commit run --all-files` | Manually triggers all pre-commit hooks |

---

## Notebooks

1. **`notebooks/01_eda.ipynb`** — Exploratory data analysis of the face dataset and identity splits.
2. **`notebooks/02_model_training.ipynb`** — Model training loop, learning curves, and t-SNE embedding space visualizations.
3. **`notebooks/03_smart_gate_demo.ipynb`** — End-to-end SmartGate enrollment, FAR/TAR calibration, and probe face verification demos.

---

## Engineering Stack & Quality Checks

* **Package Management:** [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`)
* **Linting & Formatting:** [`ruff`](https://docs.astral.sh/ruff/) (Google-style docstrings, PEP 8, 96-character line limit)
* **Static Type Checking:** [`mypy`](https://mypy-lang.org/) across `src/`
* **CI/CD:** GitHub Actions workflows (`.github/workflows/ci.yml` and `tests.yml`) automatically validate formatting, linting, typing, and unit tests on every push and pull request.
* **Local Hooks:** [`pre-commit`](https://pre-commit.com/) enforces whitespace/YAML/TOML hygiene, blocks files over 5 MB, and runs Ruff before commits.

---

## License

This project is licensed under the MIT License.
