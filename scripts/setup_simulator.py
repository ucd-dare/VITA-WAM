"""Bind a dedicated Python environment to one official LIBERO checkout."""
import argparse
import json
from pathlib import Path
import sysconfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    root = repo / "libero" / "libero"
    paths = {"benchmark_root": root, "bddl_files": root / "bddl_files",
             "init_states": root / "init_files", "assets": (args.assets or root / "assets").resolve()}
    for path in paths.values():
        if not path.is_dir():
            parser.error(f"Missing benchmark directory: {path}")
    # Some simulator classes locate assets relative to the package source.
    package_assets = root / "assets"
    if args.assets and package_assets.resolve() != paths["assets"]:
        if package_assets.exists() or package_assets.is_symlink():
            parser.error(f"{package_assets} already refers to a different asset directory")
        package_assets.symlink_to(paths["assets"], target_is_directory=True)
    config = args.config.resolve()
    datasets = config / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    paths["datasets"] = datasets
    binding = Path(sysconfig.get_paths()["purelib"]) / "vita_wam_libero.pth"
    for path, value in [(binding, str(repo) + "\n"),
                        (config / "config.yaml", json.dumps({k: str(v) for k, v in paths.items()}, indent=2) + "\n")]:
        if path.exists() and path.read_text() != value:
            parser.error(f"{path} already selects a different installation")
        path.write_text(value)
    print(f"LIBERO_CONFIG_PATH={config}")


if __name__ == "__main__":
    main()
