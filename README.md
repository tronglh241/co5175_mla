# CO5175 Machine Learning and Applications

This repository contains the source code for the course assignment on **CNN vs Vision Transformer for image
classification**.

## Contents

- [Environment setup](#environment-setup)
- [Tested environment](#tested-environment)
- [Running experiments](#running-experiments)
- [Building the report](#building-the-report)

## Environment setup

### Prerequisites

- Linux (tested on Zorin OS 17.3)
- [Conda](https://docs.conda.io/en/latest/) (Miniconda or Anaconda)
- NVIDIA GPU with a driver compatible with CUDA 12.6 (recommended; CPU-only
  execution is possible but slow)

### Installation

**1. Create and activate the environment** (Python 3.12 is required):

```bash
conda create -n co5175_mla python=3.12 -y
conda activate co5175_mla
```

**2. Install PyTorch.** Install the PyTorch build that matches your system by using the selector at
<https://pytorch.org/get-started/locally/>. Do this before installing the
other dependencies. For example, for Linux with pip and CUDA 12.6:

```bash
pip install torch==2.14.1 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cu126
```

**3. Install the remaining dependencies:**

```bash
pip install -r requirements.txt
```

**4. Verify the installation:**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
flame --help
```

The first command prints the installed PyTorch version, followed by `True` if
a GPU is available to PyTorch.

## Tested environment

All reported results were produced with the following configuration:

| Component        | Version                                  |
| ---------------- | ---------------------------------------- |
| OS               | Zorin OS 17.3 (Linux kernel 6.8.0)       |
| CPU              | Intel Core i7-10750H                     |
| GPU              | NVIDIA GeForce RTX 2060 (6 GB, sm_75)    |
| NVIDIA driver    | 570.195.03                               |
| Python           | 3.12.16                                  |
| PyTorch          | 2.14.1+cu126                             |
| torchvision      | 0.29.1+cu126                             |
| CUDA runtime     | 12.6                                     |
| cuDNN            | 9.10.2                                   |
| PyTorch Ignite   | 0.5.5                                    |
| flame            | 0.2.0 (commit `4ecafa8`)                 |
| tensorboard      | 2.21.0                                   |

## Running experiments

All experiments are defined by flame YAML configs in `configs/`.

### Training

Train a single configuration:

```bash
flame run configs/train.yml
```

Monitor training with TensorBoard:

```bash
tensorboard --logdir logs/
```

## Building the report

The report is built inside a Docker container, so no LaTeX installation is
required on the host. Docker is the only requirement; if it is not installed,
follow the official guide at <https://docs.docker.com/get-started/get-docker/>.

Build the report:

```bash
bash scripts/report/build.sh
```

The compiled PDF is written to `reports/report.pdf`.
