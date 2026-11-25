<div align="center">

<h2><nobr>VITA-WAM: Manifold-Aligned World-Action Modeling</nobr><br><nobr>for Real-Time Robot Control</nobr></h2>

<p><b>Boqi Zhao</b><sup>&#42;</sup> &middot; <b>Dechen Gao</b><sup>&#42;</sup> &middot; <b>Hanchu Zhou</b> &middot; <b>Hang Wang</b> &middot; <b>Junshan Zhang</b><sup>&dagger;</sup></p>

<p><sup>&#42;</sup> Equal contributors &middot; <sup>&dagger;</sup> Corresponding author</p>

<a href="https://arxiv.org/pdf/2611.31195v1"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="Paper on arXiv"></a> <a href="https://ucd-dare.github.io/VITA-WAM/"><img src="https://img.shields.io/badge/Project-Website-176760" alt="Project website"></a>

</div>

**VITA-WAM** learns a starting point for action generation from the camera views, language instruction, and robot state. During training, flow latent alignment brings this observation representation closer to the demonstrated action in latent space. The resulting flow is simple enough for the policy to generate an action chunk in a single integration step. In the paper’s one-step evaluation, VITA-WAM achieved 98.70% success on LIBERO and 70.80% on LIBERO-Plus at 55.67 ms inference latency.

<div align="center">
  <img src="assets/vita-flow-manifold-alignment.png" alt="Figure 1 from VITA-WAM. Conventional flow matching transports Gaussian noise to actions. VITA flow matching jointly learns and aligns the source and target manifolds to simplify the transport paths." width="85%">
</div>

---

## Table of Contents

- [Release Progress](#release-progress)
- [File Structure](#file-structure)
- [Environment Setup](#environment-setup)
- [Model Preparation](#model-preparation)
- [Inference with Released Checkpoints](#inference-with-released-checkpoints)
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

For rollouts, install the dependencies and assets for the chosen simulator. Use separate environments for LIBERO and LIBERO-Plus. [Simulator setup](docs/setup.md)

## Model Preparation

Set the directory for the Wan VAE, UMT5 encoder, and tokenizer. The trained policy checkpoint supplies both transformer backbones.

```bash
mkdir -p checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
export DIFFSYNTH_DOWNLOAD_SOURCE=huggingface
```

**VITA-WAM policy checkpoints.** Place the step-20,000 checkpoint for the policy you want to evaluate at the path below. Both statistics files are included in the repository. The public Google Drive download link is pending. The evaluator uses the matching statistics automatically. [Checkpoint provenance](docs/provenance.md)

| Profile | Checkpoint path | Normalization statistics |
|---|---|---|
| `k1` (default) | `checkpoints/k1/step_020000.pt` | `configs/stats/k1.json` |
| `k2` | `checkpoints/k2/step_020000.pt` | `configs/stats/k2.json` |

## Inference with Released Checkpoints

### LIBERO

To check a K=1 installation, run one episode in each of the four vanilla LIBERO suites.

```bash
conda activate vitawam
export LIBERO_CONFIG_PATH="$PWD/.simulators/libero"
python scripts/evaluate.py libero --profile k1 \
  --checkpoint checkpoints/k1/step_020000.pt \
  --output results/libero-k1-smoke --smoke
```

### LIBERO-Plus

In the configured Plus environment, run one task from each of the seven perturbation categories.

```bash
conda activate vita-plus
export LIBERO_CONFIG_PATH="$PWD/.simulators/plus"
export MAGICK_HOME="$CONDA_PREFIX"
export LD_LIBRARY_PATH="$MAGICK_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python scripts/evaluate.py libero-plus --profile k1 \
  --checkpoint checkpoints/k1/step_020000.pt \
  --output results/libero-plus-k1-smoke --smoke
```

For either benchmark, omit `--smoke` and choose a fresh output directory to run the full evaluation. For K=2, pass `--profile k2` and its checkpoint. [Evaluation protocol and output format](docs/evaluation.md)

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
