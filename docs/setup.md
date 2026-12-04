# Environment setup

Use Linux x86-64, Python 3.11, and the CUDA 12.8 PyTorch build. Policy rollouts require a BF16-capable NVIDIA GPU and EGL. LIBERO and LIBERO-Plus both provide the `libero.libero` module. Use one Python environment per simulator and run the commands from the release checkout.

## Simulator installation

From the inference checkout, run the installer for each benchmark you intend to evaluate. The scripts use Conda, Git, and, for Plus, `unzip`.

| Benchmark | One-time command | Conda environment |
|---|---|---|
| LIBERO | `bash scripts/setup/install_libero.sh` | `vitawam` |
| LIBERO-Plus | `bash scripts/setup/install_libero_plus.sh` | `vita-plus` |

Each installer creates the named environment if needed, installs the inference package and simulator dependencies, checks out the benchmark revision used by the release, and registers its paths under `.simulators/`. The Plus installer also installs ImageMagick and extracts the official perturbation assets. A prepared asset directory is reused on subsequent runs.

The two entry points follow FasterWAM’s benchmark-specific setup convention. [FasterWAM LIBERO installer](https://github.com/hustvl/FasterWAM/blob/main/scripts/setup/install_libero.sh) · [FasterWAM LIBERO-Plus installer](https://github.com/hustvl/FasterWAM/blob/main/scripts/setup/install_libero_plus.sh)

## Foundation assets

Set `DIFFSYNTH_MODEL_BASE_PATH` to a writable checkpoint directory. Downloads use Hugging Face by default. Set `DIFFSYNTH_DOWNLOAD_SOURCE=modelscope` to use ModelScope. The runtime fetches the official Wan2.2 VAE, UMT5 encoder, and Wan tokenizer into their model-ID subdirectories. Existing converted VAE and UMT5 safetensors are also supported. Allow space for the two roughly 12 GB policies and the separate foundation assets. Set `DIFFSYNTH_SKIP_DOWNLOAD=true` for an already populated offline installation. [Wan](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)

Run `python -m pytest -q tests` in the vanilla environment.
