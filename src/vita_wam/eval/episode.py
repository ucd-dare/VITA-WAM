"""Run the native KV-only policy against official simulator initial states."""
from collections import deque
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image

from vita_wam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from .libero_utils import (
    LIBERO_ENV_RESOLUTION, get_libero_env, get_libero_image, get_libero_dummy_action,
    invert_gripper_action, quat2axisangle, save_rollout_video,
)
from .renderer import initialize_episode, make_context_current

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

MAX_STEPS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400, "libero_10": 700}


def _center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


def _normalize_proprio(
    proprio: np.ndarray,
    processor: FastWAMProcessor,
) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged state key in shape_meta['state']."
        )
    state_key = state_meta[0]["key"]

    state_batch = {"state": {state_key: torch.as_tensor(proprio, dtype=torch.float32).unsqueeze(0)}}
    state_batch = processor.action_state_transform(state_batch)
    state_batch = processor.normalizer.forward(state_batch)
    return state_batch["state"][state_key]


def _obs_to_model_input(
    obs: dict,
    cfg: DictConfig,
    processor: FastWAMProcessor,
    width: int,
    height: int,
    device: str,
    dtype: torch.dtype,
):
    imgs = get_libero_image(obs)
    image_meta = processor.shape_meta["images"]
    if len(image_meta) < int(processor.num_output_cameras):
        raise ValueError(
            f"shape_meta.images has {len(image_meta)} entries, "
            f"but num_output_cameras={processor.num_output_cameras}."
        )

    def _meta_to_hw(meta: dict, camera_idx: int) -> tuple[int, int]:
        shape = meta["shape"]
        if len(shape) != 3:
            raise ValueError(f"shape_meta.images[{camera_idx}].shape must be [C,H,W], got {shape}")
        return int(shape[1]), int(shape[2])

    concatenation = cfg.observation.get("concat_multi_camera", "horizontal")
    num_cameras = processor.num_output_cameras
    if num_cameras == 1:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        rgb = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
    elif num_cameras == 2:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        wrist_h, wrist_w = _meta_to_hw(image_meta[1], camera_idx=1)
        primary = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
        wrist = _center_crop_resize(imgs["wrist_image"], width=wrist_w, height=wrist_h)
        if concatenation == "horizontal":
            rgb = np.concatenate([primary, wrist], axis=1)
        elif concatenation == "vertical":
            rgb = np.concatenate([primary, wrist], axis=0)
        else:
            raise ValueError(f"Invalid concat_multi_camera: {concatenation}")
    else:
        raise ValueError(f"LIBERO eval currently supports num_output_cameras in [1, 2], got {num_cameras}.")

    actual_h, actual_w = int(rgb.shape[0]), int(rgb.shape[1])
    expected_h, expected_w = int(height), int(width)
    image_shapes = [meta["shape"] for meta in image_meta]
    assert actual_h == expected_h and actual_w == expected_w, (
        "Input image size mismatch after per-camera resize + concat: "
        f"got (H,W)=({actual_h},{actual_w}), expected (H,W)=({expected_h},{expected_w}) "
        f"from observation.video_size={[expected_h, expected_w]}; "
        f"shape_meta.images={image_shapes}, concat_multi_camera={concatenation}."
    )

    x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    x = x * (2.0 / 255.0) - 1.0

    proprio = _normalize_proprio(_extract_sim_state(obs), processor)

    return x, proprio, imgs


def _extract_sim_state(obs: dict) -> np.ndarray:
    """Build simulator state from current observation.

    This is used as proprio input for model inference.
    """
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)
    return state


def _denormalize_action(action: torch.Tensor, processor: FastWAMProcessor) -> np.ndarray:
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action tensor [B, T, D], got {tuple(action.shape)}")

    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged action key in shape_meta['action']."
        )

    action_key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    action = action.to(dtype=torch.float32, device="cpu")
    denorm = normalizer.backward(action)
    return denorm.numpy()


@torch.no_grad()
def predict_actions(obs, description, model, processor, cfg, model_device):
    height, width = cfg.observation.video_size
    image, proprio, images = _obs_to_model_input(
        obs, cfg, processor, width, height, model_device, model.torch_dtype,
    )
    prediction = model.infer_action(
        prompt=DEFAULT_PROMPT.format(task=description), input_image=image, proprio=proprio,
        action_horizon=32, num_inference_steps=cfg.eval_num_inference_steps,
        seed=cfg.seed, rand_device="cpu", compile_action_infer=False,
    )
    actions = _denormalize_action(prediction["action"], processor)[0]
    actions[..., -1] = actions[..., -1] * 2 - 1
    actions = invert_gripper_action(actions)
    actions[..., -1] = np.sign(actions[..., -1])
    if actions.shape != (32, 7) or not np.isfinite(actions).all():
        raise ValueError("Invalid VITA-WAM action chunk")
    return actions, images


def run_episode(env, initial_state, description, model, processor, cfg, device):
    env.reset()
    initialize_episode(env)
    obs = env.set_init_state(initial_state)
    for _ in range(cfg.EVALUATION.num_steps_wait):
        make_context_current(env)
        obs, _, _, _ = env.step(get_libero_dummy_action())

    pending = deque()
    images = []
    for _ in range(MAX_STEPS[cfg.EVALUATION.task_suite_name]):
        if not pending:
            for camera in ("agentview_image", "robot0_eye_in_hand_image"):
                frame = np.asarray(obs[camera])
                if frame.shape != (256, 256, 3) or frame.dtype != np.uint8:
                    raise ValueError(f"Invalid RGB observation from {camera}")
                if not images and cfg.EVALUATION.smoke and not frame.any():
                    raise RuntimeError(
                        f"Black first policy frame from {camera} after settling in "
                        f"{cfg.EVALUATION.task_suite_name} task {cfg.EVALUATION.task_id}"
                    )
            if not np.isfinite(env.sim.get_state().flatten()).all():
                raise ValueError("Nonfinite simulator state")
            actions, frame_pair = predict_actions(obs, description, model, processor, cfg, device)
            pending.extend(actions[:cfg.EVALUATION.replan_steps].tolist())
        else:
            frame_pair = get_libero_image(obs)
        images.append(frame_pair)
        make_context_current(env)
        obs, _, done, _ = env.step(pending.popleft())
        if done:
            return True, images
    return False, images


def run_single_task(task, initial_states, model, processor, cfg, video_dir: Path, device):
    env, description = get_libero_env(task, LIBERO_ENV_RESOLUTION, cfg.seed)
    wins, losses = [], []
    try:
        for index, state in enumerate(initial_states):
            success, frames = run_episode(env, state, description, model, processor, cfg, device)
            (wins if success else losses).append(index)
            save_rollout_video(video_dir, frames, f"task{cfg.EVALUATION.task_id}_trial{index}")
        return {"successes": len(wins), "success_episodes": wins, "failure_episodes": losses,
                "task_description": description, "renderer_device_audit": env._vita_renderer_audit}
    finally:
        env.close()
