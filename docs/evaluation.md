# Evaluation

Activate the matching simulator environment and export its `LIBERO_CONFIG_PATH` from the setup guide. Select one logical CUDA device with `--device` (default 0). The runner matches the EGL display to the selected CUDA device using its PCI address and verifies the active renderer after reset. Run one process per output directory.

## Second-server commands

In the vanilla environment, run both checkpoints on one trial in each suite:

```bash
export LIBERO_CONFIG_PATH="$PWD/.simulators/libero"
for profile in k1 k2; do
  python scripts/evaluate.py libero --profile "$profile" --checkpoint "checkpoints/$profile/step_020000.pt" \
    --output "results/libero-$profile-smoke" --smoke
done
```

In the Plus environment, run one trial in each perturbation category:

```bash
export LIBERO_CONFIG_PATH="$PWD/.simulators/plus"
for profile in k1 k2; do
  python scripts/evaluate.py libero-plus --profile "$profile" --checkpoint "checkpoints/$profile/step_020000.pt" \
    --output "results/plus-$profile-smoke" --smoke
done
```

The smoke check stops if either camera is completely black on the first policy observation after settling. Review both views in the saved videos. A successful smoke produces **4 vanilla episodes** or **7 Plus episodes** with per-task videos and results. For full evaluation, omit `--smoke` and use a fresh output name such as `results/libero-k1-full`. Resume an interrupted run by repeating its original command with the same checkpoint and output. The runner resumes at task boundaries. It validates each saved task's trial indices and run identity before counting it. The overall success rate is the sum of successful episodes divided by the number attempted. Each summary includes suite totals and Plus also includes category totals.

For a local strict weight-load check, use `python scripts/evaluate.py libero --profile k1 --checkpoint checkpoints/k1/step_020000.pt --check-cpu`. This needs the VAE and sufficient host memory for the model and temporary checkpoint buffers. Repeat with the K=2 file and profile.

## Protocol comparison

| Decision | VITA-WAM release | Comparison |
|---|---|---|
| Vanilla episodes | 10 tasks per suite, four suites, first 50 official initial states per task | FastWAM and OpenVLA-OFT use the suite loader and 50 trials. |
| Reset and episode cap | Seed 42, reset, set official state, 30 settling actions. Then 400 policy steps for Spatial, Object, Goal and 700 for LIBERO-10. | FastWAM uses these limits. OpenVLA-OFT uses 10 settling actions and caps of 220, 280, 300, 520 respectively. |
| Images and state | Rotate agent and wrist RGB 180°, resize each to 224 square, place wrist on the right. Concatenate position, axis-angle rotation, and two gripper positions. | Both reference policy repos correct the simulator camera orientation. The horizontal layout and normalization come from the VITA-WAM training processor. |
| Actions | Use checkpoint statistics, map gripper to the simulator sign convention, binarize, execute the first 10 of 32 actions, then replan. | Matches the recorded FastWAM-style replanning interval. OpenVLA-OFT defaults to eight open-loop steps. |
| Inference and scoring | Eager BF16, native K, seed 42, CPU inference RNG, success on simulator completion. | Recent FastWAM enables compiled inference by default. VITA-WAM uses the recorded eager setting. |
| Plus episodes | One trial using official state index zero for each of 10,030 tasks. Keep the official virtual BDDL filename and language instruction when constructing the environment. | The Plus authors specify one trial per task. The starVLA Plus launcher uses the same single official initial state and rotates both cameras 180°. Its evaluator uses 10 settling actions. Their environment parses virtual camera and robot perturbations from the filename and their state loader handles object/layout variants. |

The Plus manifest checks task-name and official-ID alignment against the benchmark classification file, counts all four suites and seven categories, and resolves the BDDL and initial-state assets. The seven categories are background textures, robot initial states, camera viewpoints, language instructions, sensor noise, object layout, and lighting. The four full-suite case counts are 2,402 spatial, 2,518 object, 2,591 goal, and 2,519 LIBERO-10. A smoke run has a separate identity from a full run.

[FastWAM evaluator](https://github.com/yuantianyuan01/FastWAM/blob/main/experiments/libero/eval_libero_single.py) · [FastWAM defaults](https://github.com/yuantianyuan01/FastWAM/blob/main/configs/sim_libero.yaml) · [OpenVLA-OFT evaluator](https://github.com/moojink/openvla-oft/blob/main/experiments/robot/libero/run_libero_eval.py) · [Official LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [Official LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) · [starVLA Plus launcher](https://github.com/starVLA/starVLA/blob/starVLA_dev/examples/simBenchmarks/LIBERO-plus/eval_files/eval_libero.sh) · [starVLA Plus evaluator](https://github.com/starVLA/starVLA/blob/starVLA_dev/examples/simBenchmarks/LIBERO-plus/eval_files/eval_libero.py)
