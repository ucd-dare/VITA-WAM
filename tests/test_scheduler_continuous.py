import torch

from vita_wam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler


def test_partial_schedule_constant_velocity_oracle():
    scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=5.0)
    for start_timestep in (torch.tensor([800.0]), torch.tensor([800.0, 250.0])):
        batch_size = start_timestep.shape[0]
        start_sigma = start_timestep / 1000.0
        for steps in (1, 2, 4, 8):
            timesteps, deltas = scheduler.build_partial_inference_schedule(
                num_inference_steps=steps,
                start_timestep=start_timestep,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            assert timesteps.shape == (steps, batch_size)
            assert deltas.shape == (steps, batch_size)
            assert torch.allclose(timesteps[0] / 1000.0, start_sigma)
            assert torch.allclose(deltas.sum(dim=0), -start_sigma)

            sample = torch.zeros(batch_size, 2, 4)
            velocity = torch.ones_like(sample)
            for delta in deltas:
                sample = scheduler.step(velocity, delta, sample)
            expected = -start_sigma.view(batch_size, 1, 1).expand_as(sample)
            assert torch.allclose(sample, expected)


def test_partial_schedule_step_is_differentiable():
    scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=5.0)
    start_timestep = torch.tensor([800.0, 300.0])
    _, deltas = scheduler.build_partial_inference_schedule(
        num_inference_steps=2,
        start_timestep=start_timestep,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    sample = torch.randn(2, 3, 4, requires_grad=True)
    velocity = sample * 2.0
    out = sample
    for delta in deltas:
        out = scheduler.step(velocity, delta, out)
    loss = out.square().mean()
    loss.backward()
    assert sample.grad is not None
    assert torch.isfinite(sample.grad).all()
