"""LIBERO-Plus task metadata, path resolution, and result aggregation helpers."""

from __future__ import annotations

import io
import json
import os
import re
from collections import defaultdict
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator


LIBERO_PLUS_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
EXPECTED_SUITE_COUNTS = {
    "libero_spatial": 2402,
    "libero_object": 2518,
    "libero_goal": 2591,
    "libero_10": 2519,
}
EXPECTED_CATEGORY_COUNTS = {
    "Background Textures": 1076,
    "Robot Initial States": 1550,
    "Camera Viewpoints": 1599,
    "Language Instructions": 1537,
    "Sensor Noise": 1601,
    "Objects Layout": 1525,
    "Light Conditions": 1142,
}
EXPECTED_DIFFICULTY_COUNTS = {
    "1": 1644,
    "2": 2202,
    "3": 2094,
    "4": 1886,
    "5": 2083,
    "unclassified": 121,
}
EXPECTED_TASK_COUNT = 10030


@dataclass(frozen=True)
class LiberoPlusTask:
    global_index: int
    suite: str
    task_index: int
    official_id: int
    name: str
    category: str
    difficulty_level: int | None
    problem_folder: str
    bddl_file: str
    bddl_path: str
    resolved_bddl_path: str
    init_states_file: str
    resolved_init_states_path: str


def _task_value(task: Any, name: str) -> str:
    value = getattr(task, name, None)
    if value is None and isinstance(task, dict):
        value = task.get(name)
    if value is None:
        raise ValueError(f"LIBERO task has no {name!r}: {task!r}")
    return str(value)


def resolve_bddl_path(task: Any, bddl_root: str | Path) -> tuple[Path, Path]:
    problem_folder = _task_value(task, "problem_folder")
    bddl_file = _task_value(task, "bddl_file")
    virtual_path = Path(bddl_root) / problem_folder / bddl_file
    resolved_path = virtual_path
    if not resolved_path.is_file() and "_view_" in bddl_file and "_initstate_" in bddl_file:
        resolved_path = Path(bddl_root) / problem_folder / (bddl_file.split("_view_", 1)[0] + ".bddl")
    return virtual_path.resolve(strict=False), resolved_path.resolve(strict=False)


def resolve_init_states_path(task: Any, init_states_root: str | Path) -> Path:
    problem_folder = _task_value(task, "problem_folder")
    filename = _task_value(task, "init_states_file")
    suffix = Path(filename).suffix

    if "_language_" in filename:
        resolved_name = filename.split("_language_", 1)[0] + suffix
        return (Path(init_states_root) / problem_folder / resolved_name).resolve(strict=False)
    if "_view_" in filename:
        resolved_name = filename.split("_view_", 1)[0] + suffix
        return (Path(init_states_root) / problem_folder / resolved_name).resolve(strict=False)
    if "_add_" in filename or "_level" in filename:
        return (Path(init_states_root) / "libero_newobj" / problem_folder / filename).resolve(strict=False)
    if "_light_" in filename:
        resolved_name = filename.split("_light_", 1)[0] + suffix
        return (Path(init_states_root) / problem_folder / resolved_name).resolve(strict=False)
    if "_tb_" in filename:
        resolved_name = re.sub(r"_tb_\d+", "", filename)
        return (Path(init_states_root) / problem_folder / resolved_name).resolve(strict=False)
    if "_table_" in filename:
        resolved_name = re.sub(r"_table_\d+", "", filename)
        return (Path(init_states_root) / problem_folder / resolved_name).resolve(strict=False)
    return (Path(init_states_root) / problem_folder / filename).resolve(strict=False)


def _normalize_task_name(value: str) -> str:
    return value[:-5] if value.endswith(".bddl") else value


def build_task_manifest() -> dict[str, Any]:
    """Build and validate the canonical 10,030-task Plus manifest.

    The caller must select the Plus package and LIBERO_CONFIG_PATH before import.
    """
    from libero.libero import benchmark, get_libero_path
    import libero.libero.benchmark as benchmark_module

    package_root = Path(benchmark_module.__file__).resolve().parent
    classification_path = package_root / "task_classification.json"
    classification = json.loads(classification_path.read_text(encoding="utf-8"))
    benchmark_dict = benchmark.get_benchmark_dict()
    bddl_root = Path(get_libero_path("bddl_files"))
    init_states_root = Path(get_libero_path("init_states"))

    records: list[LiberoPlusTask] = []
    suite_counts: dict[str, int] = {}
    category_counts: defaultdict[str, int] = defaultdict(int)
    difficulty_counts: defaultdict[str, int] = defaultdict(int)
    global_index = 0
    for suite_name in LIBERO_PLUS_SUITES:
        # LIBERO-Plus prints the complete task order when a suite is created.
        # Suppress that upstream diagnostic while retaining validation below.
        with redirect_stdout(io.StringIO()):
            suite = benchmark_dict[suite_name]()
        labels = classification.get(suite_name)
        if not isinstance(labels, list):
            raise ValueError(f"Missing task classifications for {suite_name}")
        if len(labels) != int(suite.n_tasks):
            raise ValueError(
                f"Classification/task count mismatch for {suite_name}: "
                f"{len(labels)} != {suite.n_tasks}"
            )
        suite_counts[suite_name] = int(suite.n_tasks)
        for task_index, label in enumerate(labels):
            if int(label["id"]) != task_index + 1:
                raise ValueError(f"Non-contiguous official ID for {suite_name}[{task_index}]")
            difficulty_raw = label.get("difficulty_level")
            difficulty = None if difficulty_raw is None else int(difficulty_raw)
            if difficulty is not None and difficulty not in range(1, 6):
                raise ValueError(f"Invalid difficulty for {suite_name}[{task_index}]")
            task = suite.get_task(task_index)
            task_name = _normalize_task_name(_task_value(task, "name"))
            label_name = _normalize_task_name(str(label["name"]))
            if task_name != label_name:
                raise ValueError(
                    f"Task/classification order mismatch for {suite_name}[{task_index}]: "
                    f"{task_name!r} != {label_name!r}"
                )
            virtual_bddl, resolved_bddl = resolve_bddl_path(task, bddl_root)
            resolved_init = resolve_init_states_path(task, init_states_root)
            category = str(label["category"])
            category_counts[category] += 1
            difficulty_counts["unclassified" if difficulty is None else str(difficulty)] += 1
            records.append(
                LiberoPlusTask(
                    global_index=global_index,
                    suite=suite_name,
                    task_index=task_index,
                    official_id=int(label["id"]),
                    name=task_name,
                    category=category,
                    difficulty_level=difficulty,
                    problem_folder=_task_value(task, "problem_folder"),
                    bddl_file=_task_value(task, "bddl_file"),
                    bddl_path=str(virtual_bddl),
                    resolved_bddl_path=str(resolved_bddl),
                    init_states_file=_task_value(task, "init_states_file"),
                    resolved_init_states_path=str(resolved_init),
                )
            )
            global_index += 1

    if suite_counts != EXPECTED_SUITE_COUNTS:
        raise ValueError(f"Unexpected Plus suite counts: {suite_counts}")
    if dict(category_counts) != EXPECTED_CATEGORY_COUNTS:
        raise ValueError(f"Unexpected Plus category counts: {dict(category_counts)}")
    if dict(difficulty_counts) != EXPECTED_DIFFICULTY_COUNTS:
        raise ValueError(f"Unexpected Plus difficulty counts: {dict(difficulty_counts)}")
    if len(records) != EXPECTED_TASK_COUNT:
        raise ValueError(f"Unexpected Plus task count: {len(records)}")

    missing_bddl = [r.name for r in records if not Path(r.resolved_bddl_path).is_file()]
    missing_init = [r.name for r in records if not Path(r.resolved_init_states_path).is_file()]
    if missing_bddl or missing_init:
        raise FileNotFoundError(
            f"Unresolved Plus files: missing_bddl={len(missing_bddl)} "
            f"missing_init={len(missing_init)} examples={(missing_bddl + missing_init)[:5]}"
        )

    return {
        "schema": "fastwam-libero-plus-task-manifest-v1",
        "task_count": len(records),
        "suite_counts": suite_counts,
        "category_counts": dict(category_counts),
        "difficulty_counts": dict(difficulty_counts),
        "tasks": [asdict(record) for record in records],
    }


def select_canary_tasks(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for index, category in enumerate(EXPECTED_CATEGORY_COUNTS):
        target_suite = LIBERO_PLUS_SUITES[index % len(LIBERO_PLUS_SUITES)]
        matches = [
            task
            for task in manifest["tasks"]
            if str(task["category"]) == category and str(task["suite"]) == target_suite
        ]
        if not matches:
            raise ValueError(
                f"No canary task for category={category!r}, suite={target_suite!r}"
            )
        selected.append(matches[0])
    if {str(task["category"]) for task in selected} != set(EXPECTED_CATEGORY_COUNTS):
        raise ValueError("Canary categories are incomplete")
    if {str(task["suite"]) for task in selected} != set(LIBERO_PLUS_SUITES):
        raise ValueError("Canary suites are incomplete")
    return selected


@contextmanager
def trusted_libero_init_state_loading() -> Iterator[None]:
    """Temporarily enable full pickle loading only for pinned official init states."""
    key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    force_key = "TORCH_FORCE_WEIGHTS_ONLY_LOAD"
    if os.environ.get(force_key, "").strip().lower() in {"1", "y", "yes", "true"}:
        raise RuntimeError(f"{force_key} conflicts with trusted LIBERO init-state loading")
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
