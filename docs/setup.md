# Environment setup

Use Linux x86-64, Python 3.11, and the CUDA 12.8 PyTorch build. Policy rollouts require a BF16-capable NVIDIA GPU and EGL. LIBERO and LIBERO-Plus both provide the `libero.libero` module. Use one Python environment per simulator and run the commands from the release checkout.

## Vanilla LIBERO

```bash
conda create -y -n vitawam -c conda-forge python=3.11 pip
conda activate vitawam
python -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . -r requirements/eval.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout --detach ':/^Add support for dataset download from huggingface'
python scripts/setup_simulator.py third_party/LIBERO --config .simulators/libero
export LIBERO_CONFIG_PATH="$PWD/.simulators/libero"
python -m pip check
```

The selected vanilla snapshot is the March 15, 2025 change adding Hugging Face dataset download. The setup script registers the source checkout in the active environment and writes its asset paths. Export the corresponding `LIBERO_CONFIG_PATH` in each new shell.

## LIBERO-Plus

```bash
conda create -y -n vita-plus -c conda-forge python=3.11 pip imagemagick
conda activate vita-plus
export MAGICK_HOME="$CONDA_PREFIX"
export LD_LIBRARY_PATH="$MAGICK_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . -r requirements/plus.txt
git clone https://github.com/sylvestf/LIBERO-plus.git third_party/LIBERO-plus
git -C third_party/LIBERO-plus checkout --detach ':/^update task_classification.json with difficulty label'
huggingface-cli download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir data/libero-plus
unzip -q data/libero-plus/assets.zip -d third_party/LIBERO-plus/libero/libero
python scripts/setup_simulator.py third_party/LIBERO-plus --config .simulators/plus
export LIBERO_CONFIG_PATH="$PWD/.simulators/plus"
python -m pip check
```

The Plus source is the January 21, 2026 task-classification revision. Confirm that `third_party/LIBERO-plus/libero/libero/assets` exists after extraction. Wand uses ImageMagick's native shared library. If installed into a separate prefix, set `MAGICK_HOME` to that prefix and prepend its `lib` directory to `LD_LIBRARY_PATH` before starting Python. [LIBERO-Plus installation and assets](https://github.com/sylvestf/LIBERO-plus)

## Foundation assets

Set `DIFFSYNTH_MODEL_BASE_PATH` to a writable checkpoint directory and `DIFFSYNTH_DOWNLOAD_SOURCE=huggingface`. The runtime fetches the official Wan2.2 VAE, UMT5 encoder, and Wan tokenizer into their model-ID subdirectories. Existing converted VAE and UMT5 safetensors are also supported. Allow space for the two roughly 12 GB policies and the separate foundation assets. Set `DIFFSYNTH_SKIP_DOWNLOAD=true` for an already populated offline installation. [Wan](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)

Run `python -m pytest -q tests` in the vanilla environment.
