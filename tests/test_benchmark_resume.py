"""Exercise task selection, interruption and recovery through the evaluation driver."""
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from omegaconf import OmegaConf
import pytest


def test_interrupted_full_libero_resumes_exactly_once(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/evaluate.py"
    spec = importlib.util.spec_from_file_location("release_evaluator", script)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    # Isolate simulator and model execution; retain the real scheduling,
    # initial-state selection, persistence, and summary logic.
    class Suite:
        n_tasks = 10

        def get_task(self, index):
            return index

        def get_task_init_states(self, index):
            return list(range(50))

    benchmark = SimpleNamespace(get_benchmark_dict=lambda: {s: Suite for s in driver.LIBERO_PLUS_SUITES})
    monkeypatch.setitem(sys.modules, "libero.libero", SimpleNamespace(benchmark=benchmark))
    episode = ModuleType("vita_wam.eval.episode")
    monkeypatch.setitem(sys.modules, "vita_wam.eval.episode", episode)
    calls = []
    def run_task(index, states, model, processor, cfg, video_dir, device):
        if len(calls) == 2 and not resume:
            raise InterruptedError()
        assert states == list(range(50))
        calls.append((cfg.EVALUATION.task_suite_name, index))
        return {"successes": 49, "success_episodes": list(range(49)), "failure_episodes": [49]}

    episode.run_single_task = run_task
    processor = SimpleNamespace(set_normalizer_from_stats=lambda stats: None)
    fake_processor = SimpleNamespace(eval=lambda: processor)
    monkeypatch.setattr("hydra.utils.instantiate", lambda *args, **kwargs: fake_processor)
    cfg = OmegaConf.create({"observation": {"processor": {}}, "eval_num_inference_steps": 1})
    monkeypatch.setattr(driver, "load_policy", lambda *args: (cfg, None, {}))
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    output = tmp_path / "results"
    output.mkdir()
    args = SimpleNamespace(profile="k1", benchmark="libero", checkpoint=checkpoint,
                           device=0, num_gpus=1, output=output, smoke=False)
    resume = False
    with pytest.raises(InterruptedError):
        driver.evaluate(args)
    assert len(calls) == 2 and not (output / "summary.json").exists()
    resume = True
    # Resume on three logical devices, exercising the real worker partition and
    # aggregation while simulating process startup without a GPU.
    devices = []
    monkeypatch.setattr(driver, "bind_device", devices.append)
    def serial_spawn(fn, args, nprocs):
        for rank in range(nprocs):
            fn(rank, *args)
    monkeypatch.setattr("torch.multiprocessing.spawn", serial_spawn)
    args.device = 1
    args.num_gpus = 3
    driver.evaluate(args)
    summary = json.loads((output / "summary.json").read_text())
    assert devices == [1, 2, 3]
    assert len(calls) == len(set(calls)) == 40
    assert (summary["successes"], summary["episodes"]) == (1960, 2000)

    args.smoke = True
    with pytest.raises(ValueError, match="separate output"):
        driver.evaluate(args)
    args.smoke = False
    path = output / "tasks/libero_goal/0.json"
    bad = json.loads(path.read_text())
    bad["failure_episodes"] = [0]
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="coverage"):
        driver.evaluate(args)
    assert not (output / "summary.json").exists()
