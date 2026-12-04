<div align="center">

<h2><nobr>VITA-WAM: Manifold-Aligned World-Action Modeling</nobr><br><nobr>for Real-Time Robot Control</nobr></h2>

<p><b>Boqi Zhao</b><sup>&#42;</sup> &middot; <b>Dechen Gao</b><sup>&#42;</sup> &middot; <b>Hanchu Zhou</b> &middot; <b>Hang Wang</b> &middot; <b>Junshan Zhang</b><sup>&dagger;</sup></p>

<p><sup>&#42;</sup> Equal contributors &middot; <sup>&dagger;</sup> Corresponding author</p>

<a href="https://arxiv.org/pdf/2611.31195v1"><ins><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="Paper on arXiv"></ins></a> <a href="https://ucd-dare.github.io/VITA-WAM/"><ins><img src="https://img.shields.io/badge/Project-Website-176760" alt="Project website"></ins></a> <a href="https://huggingface.co/ucd-dare/VITA-WAM"><ins><img src="https://img.shields.io/badge/Model-Hugging%20Face-orange?logo=huggingface" alt="VITA-WAM checkpoints on Hugging Face"></ins></a>

</div>

VITA-WAM is a world action model whose action model uses **VITA flow matching** to jointly learn source and target representations. The source encodes visual observations, language instructions, and proprioception, while the target encodes demonstrated action chunks. With task context encoded in the source, the action model needs no additional conditioning at each ODE step. During training, **Flow Latent Alignment (FLA)** encourages the source and target manifolds to align, simplifying transport between them. With a single ODE step, VITA-WAM generates a 32-action chunk in **55.67 ms under compiled inference** and **62.51 ms under native inference** on a single NVIDIA RTX 4090, achieving **2.10×** and **3.38×** speedups over 10-step Fast-WAM, respectively. VITA-WAM achieves success rates of **98.85% on LIBERO-40 (+1.65 pp)**, **70.80% on LIBERO-Plus (+21.47 pp)**, and **96.25% on real-world Franka tasks (+3.75 pp)**.

<div align="center">
  <img src="assets/vita-wam-ode-steps.gif" alt="Conventional flow matching transports Gaussian noise to actions in 10 ODE steps. During training, VITA aligns observation and action manifolds. At inference, a single ODE step connects them." width="85%">
</div>

---

## Table of Contents

- [<ins>Release Progress</ins>](#release-progress)
- [<ins>File Structure</ins>](#file-structure)
- [<ins>Environment Setup</ins>](#environment-setup)
- [<ins>Dataset Download</ins>](#dataset-download)
- [<ins>Model Preparation</ins>](#model-preparation)
- [<ins>Released Checkpoints</ins>](#released-checkpoints)
- [<ins>Evaluation</ins>](#evaluation)
- [<ins>Acknowledgments</ins>](#acknowledgments)
- [<ins>BibTeX</ins>](#bibtex)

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

## Dataset Download

### LIBERO

These demonstrations were used for training. Downloading them is optional for this inference release. The evaluation setup scripts install the simulator assets separately.

VITA-WAM uses the same preprocessed MuJoCo 3.3.2 LIBERO dataset as FastWAM:

- [<ins>yuanty/LIBERO-fastwam</ins>](https://huggingface.co/datasets/yuanty/LIBERO-fastwam)

Download the four archives and extract them under `data/libero_mujoco3.3.2`:

```bash
mkdir -p data/libero_mujoco3.3.2
huggingface-cli download yuanty/LIBERO-fastwam --repo-type dataset \
  --include 'libero_*_no_noops_lerobot.tar.gz' --local-dir data/libero_mujoco3.3.2

cd data/libero_mujoco3.3.2
for f in *.tar.gz; do
  tar -xzf "$f"
done
cd ../..
```

The resulting layout must be:

```text
data/libero_mujoco3.3.2/
├── libero_10_no_noops_lerobot/
├── libero_goal_no_noops_lerobot/
├── libero_object_no_noops_lerobot/
└── libero_spatial_no_noops_lerobot/
```

## Model Preparation

Set the directory for the Wan VAE, UMT5 encoder, and tokenizer. The trained policy checkpoint supplies both transformer backbones.

```bash
mkdir -p checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"
```

To use ModelScope instead, additionally set:

```bash
export DIFFSYNTH_DOWNLOAD_SOURCE=modelscope
```

The first evaluation run downloads any missing Wan assets into this directory, using Hugging Face by default. Both profiles reuse them.

## Released Checkpoints

The K=1 and K=2 policy checkpoints from step 20,000 and their normalization statistics are hosted on Hugging Face. Both policies support LIBERO and LIBERO-Plus. [<ins>ucd-dare/VITA-WAM</ins>](https://huggingface.co/ucd-dare/VITA-WAM)

From the repository root, download both profiles.

```bash
mkdir -p checkpoints
huggingface-cli download ucd-dare/VITA-WAM \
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
bash scripts/evaluate.sh libero --profile k1 --num-gpus 4 \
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
bash scripts/evaluate.sh libero-plus --profile k1 --num-gpus 4 \
  --checkpoint checkpoints/k1/step_020000.pt \
  --output results/libero-plus-k1-full
```

For K=2, use `--profile k2`, select `checkpoints/k2/step_020000.pt`, and choose a separate output directory.

## Acknowledgments

Our codebase is built upon:

- FastWAM: [<ins>https://github.com/yuantianyuan01/FastWAM</ins>](https://github.com/yuantianyuan01/FastWAM)
- Wan2.2: [<ins>https://github.com/Wan-Video/Wan2.2</ins>](https://github.com/Wan-Video/Wan2.2)
- LIBERO: [<ins>https://github.com/Lifelong-Robot-Learning/LIBERO</ins>](https://github.com/Lifelong-Robot-Learning/LIBERO)
- LIBERO-Plus: [<ins>https://github.com/sylvestf/LIBERO-plus</ins>](https://github.com/sylvestf/LIBERO-plus)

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

@inproceedings{gao2026vita,
  title={{VITA}: Vision-to-Action Flow Matching Policy},
  author={Dechen Gao and Boqi Zhao and Andrew Lee and Ian Chuang and Hanchu Zhou and Hang Wang and Zhe Zhao and Junshan Zhang and Iman Soltani},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=BTe5VLBjPg}
}
```
