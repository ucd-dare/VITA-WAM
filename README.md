<div align="center">

<h2><nobr>VITA-WAM: Manifold-Aligned World-Action Modeling</nobr><br><nobr>for Real-Time Robot Control</nobr></h2>

<p><b>Boqi Zhao</b><sup>&#42;</sup> &middot; <b>Dechen Gao</b><sup>&#42;</sup> &middot; <b>Hanchu Zhou</b> &middot; <b>Hang Wang</b> &middot; <b>Junshan Zhang</b><sup>&dagger;</sup></p>

<p><sup>&#42;</sup> Equal contributors &middot; <sup>&dagger;</sup> Corresponding author</p>

<a href="https://arxiv.org/pdf/2611.31195v1"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="Paper on arXiv"></a> <a href="https://ucd-dare.github.io/VITA-WAM/"><img src="https://img.shields.io/badge/Project-Website-176760" alt="Project website"></a>

</div>

VITA-WAM is a world action model whose action model uses **VITA flow matching** to jointly learn source and target representations. The source encodes visual observations, language instructions, and proprioception, while the target encodes demonstrated action chunks. With task context encoded in the source, the action model needs no additional conditioning at each ODE step. During training, **Flow Latent Alignment (FLA)** encourages the source and target manifolds to align, simplifying transport between them. With a single ODE step, VITA-WAM achieves a compiled inference latency of **55.67 ms per action chunk** on a single NVIDIA RTX 4090 and overall success rates of **98.85% on LIBERO-40** and **70.80% on LIBERO-Plus**.

<div align="center">
  <img src="assets/vita-flow-manifold-alignment.png" alt="Figure 1 from VITA-WAM. Conventional flow matching transports Gaussian noise to actions. VITA flow matching jointly learns and aligns the source and target manifolds to simplify the transport paths." width="85%">
</div>

---

## Table of Contents

- [Release Progress](#release-progress)
- [File Structure](#file-structure)
- [Environment Setup](#environment-setup)
- [Model Preparation](#model-preparation)
- [Released Checkpoints](#released-checkpoints)
- [Evaluation](#evaluation)
- [Acknowledgments](#acknowledgments)
- [BibTeX](#bibtex)

## Release Progress

- ✅ Inference code
- ⬜ Training code
- ✅ LIBERO and LIBERO-Plus evaluation code
- ✅ Model checkpoints

## File Structure

```text
VITA-WAM/
├── configs/                # Inference profiles and normalization statistics
├── scripts/
│   ├── evaluate.py         # LIBERO and LIBERO-Plus evaluation
│   └── setup_simulator.py  # Register the simulator and its assets
├── src/vita_wam/           # Policy, checkpoint loading, and observation processing
├── checkpoints/            # Downloaded foundation and policy weights
└── results/                # Evaluation summaries and videos
```

## Environment Setup

```bash
conda create -n vitawam python=3.10 -y
conda activate vitawam
pip install -U pip
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

## Model Preparation

Set the directory for the Wan VAE, UMT5 encoder, and tokenizer. The trained policy checkpoint supplies both transformer backbones.

```bash
mkdir -p checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
export DIFFSYNTH_DOWNLOAD_SOURCE=huggingface
```

The first evaluation run downloads any missing Wan assets into this directory. Both profiles reuse them.

## Released Checkpoints

The K=1 and K=2 policy checkpoints from step 20,000 and their normalization statistics are hosted on Hugging Face. Both policies support LIBERO and LIBERO-Plus. [AnchorZ/VITA-WAM](https://huggingface.co/AnchorZ/VITA-WAM)

From the repository root, download both profiles. While the model repository is private, sign in first with `huggingface-cli login` using an account with read access.

```bash
mkdir -p checkpoints
huggingface-cli download AnchorZ/VITA-WAM \
  --include 'k1/*' 'k2/*' \
  --local-dir checkpoints
```

The downloaded policy files have the following layout:

```text
checkpoints/
├── k1/
│   ├── step_020000.pt
│   └── dataset_stats.json
└── k2/
    ├── step_020000.pt
    └── dataset_stats.json
```

To download only the default K=1 policy, use `--include 'k1/*'`. The evaluator selects the matching normalization statistics from the release checkout.

## Evaluation

LIBERO and LIBERO-Plus use separate Conda environments to isolate their simulator dependencies. Run the setup command for each benchmark once. The evaluation launcher then selects the matching environment automatically.

### LIBERO

One-time setup:

```bash
bash scripts/setup/install_libero.sh
```

Evaluate K=1 across all 40 tasks with 50 trials per task.

```bash
bash scripts/evaluate.sh libero --profile k1 \
  --checkpoint checkpoints/k1/step_020000.pt \
  --output results/libero-k1-full
```

### LIBERO-Plus

One-time setup:

```bash
bash scripts/setup/install_libero_plus.sh
```

Evaluate K=1 across all 10,030 task variants with one trial per variant.

```bash
bash scripts/evaluate.sh libero-plus --profile k1 \
  --checkpoint checkpoints/k1/step_020000.pt \
  --output results/libero-plus-k1-full
```

For K=2, use `--profile k2`, select `checkpoints/k2/step_020000.pt`, and choose a separate output directory.

## Acknowledgments

Our codebase is built upon:

- FastWAM: https://github.com/yuantianyuan01/FastWAM
- Wan2.2: https://github.com/Wan-Video/Wan2.2
- LIBERO: https://github.com/Lifelong-Robot-Learning/LIBERO
- LIBERO-Plus: https://github.com/sylvestf/LIBERO-plus

We thank these teams for contributing their impressive code and models to the community.

## BibTeX

```bibtex
@misc{zhao2026vitawammanifoldalignedworldactionmodeling,
  title={VITA-WAM: Manifold-Aligned World-Action Modeling for Real-Time Robot Control},
  author={Boqi Zhao and Dechen Gao and Hanchu Zhou and Hang Wang and Junshan Zhang},
  year={2026},
  eprint={2611.31195},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2611.31195},
}
```
