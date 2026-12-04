"""Evaluate one native VITA-WAM profile on LIBERO or LIBERO-Plus."""
import argparse
import contextlib
import fcntl
import io
import json
from pathlib import Path

from omegaconf import OmegaConf
from vita_wam.eval.plus import LIBERO_PLUS_SUITES, build_task_manifest, select_canary_tasks
from vita_wam.eval.plus import trusted_libero_init_state_loading
from vita_wam.eval.renderer import atomic_json

ROOT = Path(__file__).resolve().parents[1]


def load_policy(profile, checkpoint, device, *, text_encoder=True):
    import torch
    from hydra.utils import instantiate
    from vita_wam.utils.scientific_checkpoint import load_inference_weights

    cfg = OmegaConf.load(ROOT / "configs" / f"{profile}.yaml")
    cfg.model.load_text_encoder = text_encoder
    cfg.model.skip_dit_load_from_pretrain = True
    cfg.model.action_dit_pretrained_path = None
    model = instantiate(cfg.model, device=device, model_dtype=torch.bfloat16)
    audit = load_inference_weights(model, checkpoint, allow_historical_weights=False)
    family = audit["experiment_family"]
    expected = {f"vita_wam_{profile}", f"libero40_d_multiquery_temporal_xoff_shift1_{profile}_qformer_video_kv_20k"}
    if family not in expected:
        raise ValueError(f"Checkpoint family {family!r} does not match {profile}")
    return cfg, model.eval(), audit


def benchmark_tasks(suites, plus, smoke):
    if plus:
        manifest = build_task_manifest()
        return select_canary_tasks(manifest) if smoke else manifest["tasks"]
    if any(suite.n_tasks != 10 for suite in suites.values()):
        raise ValueError("Select the vanilla LIBERO environment for this benchmark")
    return [{"suite": suite, "task_index": i} for suite in suites for i in range(1 if smoke else 10)]


def check_result(row, suite, task, trials, identity):
    if row.get("run") != identity:
        raise ValueError("Task result belongs to another run")
    wins, losses = row["success_episodes"], row["failure_episodes"]
    if (row["suite"], row["task_index"]) != (suite, task) or sorted(wins + losses) != list(range(trials)) or len(wins) != row["successes"]:
        raise ValueError(f"Invalid episode coverage for {suite} task {task}")


def load_suites():
    from libero.libero import benchmark
    with contextlib.redirect_stdout(io.StringIO()):
        return {s: benchmark.get_benchmark_dict()[s]() for s in LIBERO_PLUS_SUITES}


def evaluate(args):
    plus = args.benchmark == "libero-plus"
    suites = load_suites()
    tasks = benchmark_tasks(suites, plus, args.smoke)
    trials = 1 if plus or args.smoke else 50
    identity = {"benchmark": args.benchmark, "profile": args.profile, "smoke": args.smoke,
                "checkpoint": str(args.checkpoint), "bytes": args.checkpoint.stat().st_size,
                "modified_ns": args.checkpoint.stat().st_mtime_ns, "seed": 42, "trials": trials}
    identity_path = args.output / "run.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Select a separate output directory for each run")
    if not identity_path.exists() and any(p.name != ".lock" for p in args.output.iterdir()):
        raise ValueError("Select an empty directory for a new evaluation")
    atomic_json(identity_path, identity)
    # Each terminal summary describes all currently validated task records.
    (args.output / "summary.json").unlink(missing_ok=True)
    expected = {(r["suite"], r["task_index"]) for r in tasks}
    if len(expected) != len(tasks):
        raise ValueError("Duplicate tasks in benchmark selection")
    expected_paths = {args.output / "tasks" / suite / f"{i}.json" for suite, i in expected}
    if set((args.output / "tasks").rglob("*.json")) - expected_paths:
        raise ValueError("Results directory contains tasks outside this benchmark selection")
    pending = []
    for record in tasks:
        name, index = record["suite"], record["task_index"]
        path = args.output / "tasks" / name / f"{index}.json"
        if path.exists():
            check_result(json.loads(path.read_text()), name, index, trials, identity)
        else:
            pending.append(record)
    workers = min(args.num_gpus, len(pending))
    if workers == 1:
        run_tasks(args, args.device, suites, pending, trials, identity)
    elif workers > 1:
        from torch.multiprocessing import spawn
        spawn(run_worker, args=(args, pending, workers, trials, identity), nprocs=workers)

    counts = {}
    for record in tasks:
        name, index = record["suite"], record["task_index"]
        path = args.output / "tasks" / name / f"{index}.json"
        row = json.loads(path.read_text())
        check_result(row, name, index, trials, identity)
        for group in [name] + ([record["category"]] if plus else []):
            count = counts.setdefault(group, {"successes": 0, "episodes": 0})
            count["successes"] += row["successes"]
            count["episodes"] += trials
    total = len(tasks) * trials
    successes = sum(counts[s]["successes"] for s in suites)
    summary = {**identity, "tasks": len(tasks), "episodes": total, "successes": successes,
               "success_rate": successes / total, "groups": counts}
    atomic_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def bind_device(device):
    import torch
    from vita_wam.eval.renderer import configure_renderer
    configure_renderer(device)
    torch.cuda.set_device(device)


def run_worker(rank, args, pending, workers, trials, identity):
    device = args.device + rank
    bind_device(device)
    run_tasks(args, device, load_suites(), pending[rank::workers], trials, identity)


def run_tasks(args, device_index, suites, tasks, trials, identity):
    from hydra.utils import instantiate
    from vita_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from vita_wam.eval.episode import run_single_task
    from vita_wam.utils.pytorch_utils import set_global_seed

    device = f"cuda:{device_index}"
    set_global_seed(42, get_worker_init_fn=False)
    cfg, model, _ = load_policy(args.profile, args.checkpoint, device)
    cfg.EVALUATION = {"smoke": args.smoke, "num_trials": trials, "num_inference_steps": cfg.eval_num_inference_steps,
                      "num_steps_wait": 30, "replan_steps": 10, "binarize_gripper": True}
    processor = instantiate(cfg.observation.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(ROOT / "configs/stats" / f"{args.profile}.json")))
    for record in tasks:
        name, index = record["suite"], record["task_index"]
        result_file = args.output / "tasks" / name / f"{index}.json"
        cfg.EVALUATION.task_suite_name, cfg.EVALUATION.task_id = name, index
        set_global_seed(42, get_worker_init_fn=False)
        with trusted_libero_init_state_loading():
            states = suites[name].get_task_init_states(index)
        if len(states) < trials:
            raise ValueError(f"Missing initial states for {name} task {index}")
        video = args.output / "videos" / name
        video.mkdir(parents=True, exist_ok=True)
        row = run_single_task(suites[name].get_task(index), states[:trials], model, processor,
                              cfg, video, device)
        row.update(suite=name, task_index=index, run=identity)
        check_result(row, name, index, trials, identity)
        atomic_json(result_file, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["libero", "libero-plus"])
    parser.add_argument("--profile", choices=["k1", "k2"], default="k1")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", type=int, default=0, help="Logical CUDA device index")
    parser.add_argument("--num-gpus", type=int, default=1, help="Number of consecutive logical CUDA devices, starting at --device")
    parser.add_argument("--smoke", action="store_true", help="One trial per suite or Plus category")
    parser.add_argument("--check-cpu", action="store_true", help="Strict CPU policy load with frozen VAE")
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve(strict=True)
    if args.check_cpu:
        _, _, audit = load_policy(args.profile, args.checkpoint, "cpu", text_encoder=False)
        print(json.dumps(audit, indent=2))
        return
    if args.output is None:
        parser.error("--output is required for rollouts")
    import torch
    available = torch.cuda.device_count()
    if args.device < 0 or args.num_gpus < 1 or args.device + args.num_gpus > available:
        parser.error(f"Requested --device {args.device} --num-gpus {args.num_gpus}, but {available} CUDA devices are visible")
    bind_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args)


if __name__ == "__main__":
    main()
