# Release sources

The public model name is **VITA-WAM**. The research name for its KV-only architecture was **CONDFREE**. Older research tables also used VITA-WAM for a D-model using a different visual path. The two inference profiles correspond to the native K=1 and K=2 step-20,000 checkpoints.

| Release component | Source used | Release changes |
|---|---|---|
| Policy, source construction, decoder, Wan layers, strict loader | `condfree` K=1 campaign source and the frozen Hive K=2 handoff under `vita_wam_k2_eval/FastWAM/src/fastwam` | Shared KV-only implementation from the K=2 handoff, which predates the optional KV+VAE path in the K=1 snapshot. Public package and model renamed. State-dict keys, component layout and original checkpoint schema retained. Foundation components selected by name and validated by strict tensor loading. |
| Observation processor and statistics | Frozen evaluator processor and saved K=1 and K=2 run statistics | The profiles specify camera layout, proprioception and action normalization for checkpoint inference. |
| Vanilla evaluator | Frozen Hive evaluator under `experiments/libero` and KV-only K=1 evaluation runtime | Preserved observation/action conversions, task loops and limits. Added a single-device CLI, explicit profile check, portable output and validated task-level resume. |
| Plus evaluator | K=1 step-20,000 campaign runtime from the `feat/obs-source-action-flow` research workspace, including `experiments/libero/libero_plus_utils.py` and renderer repairs from the CONDFREE worktree | Reused official task classification, state handling, camera/robot virtual paths and physical renderer checks. Both profiles use the same benchmark driver. |
| Historical counts | K=1 package's `recorded_summary.json` and its Plus `verified_result.json`; K=2 campaign's `libero_plus/best_checkpoint.json` and `final_results.json` | Counts selected at step 20,000 for both benchmarks and both profiles. |

The destination repository contained `main` for the code release and `gh-pages` for the project website. The local release candidate branches from `main` as `release/inference`.

## Research branch inventory

| Branch | Role |
|---|---|
| `condfree` | KV-only K=1 reference; the branch also acquired optional fusion code. |
| `feat/obs-source-action-flow` | Primary research workspace, artifacts, evaluator repairs, and earlier method comparisons. |
| `release/libero40-multiquery-clean` | Earlier multiquery cleanup. |
| `eval/condfree-kv-vae-fusion`, `feat/condfree-action-mlp8`, `feat/condfree-k4`, `feat/condfree-k4-efficient-reader` | Experimental worktrees sharing the CONDFREE branch tip during inventory. |
| `feat/libero40-efficient-vae`, `feat/fld-rollout`, `stage2-armd-gaussian-kv-fld` | Data, rollout, and Gaussian ablation history. |
| `main`, `feat/fastwam-ttt` | Research repository base and test-time training branch. |
| `experiments/real-robot-franka`, `experiments/real-robot-franka-condfree` | Separate real-robot experiments. |

Native K=2 comes from the archived Hive run named `qformer_video_kv_k2_seed42`. Its handoff provides the original model source, run config, normalization statistics, and evaluation records independently of the local named branches.

## Upstream credits

The model and observation processor derive from FastWAM and its Wan backbone. The repository retains FastWAM's MIT notice and individual third-party license headers, including those on LeRobot and NVIDIA utilities. Install the simulator code and assets from the respective authors. [FastWAM](https://github.com/yuantianyuan01/FastWAM) · [Wan](https://github.com/Wan-Video/Wan2.2) · [LeRobot](https://github.com/huggingface/lerobot) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus)
