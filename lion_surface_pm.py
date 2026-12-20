"""Port the frozen XYZ schedule, surface pose decision and late PM to LION local DDIM."""

import torch

from cloudfixer_diffusion import correct
from cloudfixer_rotation import OutputPose, SURFACE_ARM

# Released ModelNet40 checkpoint gamma table SHA-256 4b3df7c8...d06119125.
CF_LEVELS = (80, 70, 60, 50, 40, 30, 20, 10, 0)
CF_GAMMA = (
    -2.932844400405884,
    -3.2090904712677,
    -3.525257110595703,
    -3.8963050842285156,
    -4.347900867462158,
    -4.926882266998291,
    -5.739089488983154,
    -7.117883682250977,
    -11.51291561126709,
)


def native_grid(alphas):
    """Closest native sigma/alpha to each released noise level, including native t0."""
    native_ratio = ((1 - alphas) / alphas).sqrt()
    target = (alphas.new_tensor(CF_GAMMA) * 0.5).exp()
    indices = (native_ratio[:, None] - target[None]).abs().argmin(0).tolist()
    if (
        len(alphas) != 1000
        or indices[-1] != 0
        or any(a <= b for a, b in zip(indices, indices[1:]))
    ):
        raise ValueError("Invalid LION schedule")
    return indices


def rotate_local(latent, pose):
    points = latent.reshape(len(latent), -1, 4)
    return torch.cat((points[..., :3] @ pose, points[..., 3:]), dim=-1).reshape_as(
        latent
    )


@torch.no_grad()
def sample_surface(lion, state, observed, decode, readout, *, num_classes=40, use_pose=True):
    from diffusers import DDIMScheduler
    from legacy_trajectory import _restore_rng, isolated_probe

    h = state["local_latent"]
    z = state["shape_latent"]
    style = lion.vae.global2style(z)
    schedule = DDIMScheduler(
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="linear",
        num_train_timesteps=1000,
        clip_sample=False,
        prediction_type="epsilon",
    )
    alphas = schedule.alphas_cumprod.to(h.device)
    indices = native_grid(alphas)
    reference = h.reshape(len(h), -1, 4)[..., :3].contiguous()
    mask = torch.ones(reference.shape[:2], device=h.device, dtype=torch.bool)
    noisy = (
        alphas[indices[0]].sqrt() * h + (1 - alphas[indices[0]]).sqrt() * state["noise"]
    )
    _restore_rng(state["rng_after_prepare"])
    saved = []
    decisions = [] if use_pose else [0.0] * len(h)
    for step, (level, index) in enumerate(zip(CF_LEVELS, indices)):
        t = h.new_full((len(h),), index + 1)
        eps = lion.priors[1](x=noisy, t=t, condition_input=style, clip_feat=None)
        clean = (noisy - (1 - alphas[index]).sqrt() * eps) / alphas[index].sqrt()
        if level in (20, 10, 0):
            # Historical terminal decoder uses the grad-enabled native branch.
            with torch.enable_grad():
                saved.append(readout(clean, z, level == 0))
        if level == 0:
            break
        points = clean.reshape(len(h), -1, 4)
        xyz = correct(
            points[..., :3].contiguous(), reference, mask, tau=0.1, retained=0.95
        )
        corrected = torch.cat((xyz, points[..., 3:]), dim=-1).reshape_as(h)
        if level == 50 and use_pose:
            with isolated_probe([lion.vae]):
                decoded = decode(clean, z)
            poses = []
            for cloud, raw in zip(decoded, observed):
                # Decoder points have their own ordering. The observed cloud supplies normals only.
                valid = torch.ones((1, len(cloud)), device=h.device, dtype=torch.bool)
                proposal = OutputPose(raw[None], valid, None, SURFACE_ARM)
                proposal.update(50, cloud[None], raw[None])
                decisions.append(proposal.updates[0]["applied_degrees"])
                poses.append(proposal.pose)
            pose = torch.stack(poses)
            corrected = rotate_local(corrected, pose)
            eps = rotate_local(eps, pose)
            reference = reference @ pose
        next_alpha = alphas[indices[step + 1]]
        noisy = next_alpha.sqrt() * corrected + (1 - next_alpha).sqrt() * eps
    logits = torch.stack(saved, 1)
    if logits.shape != (len(h), 3, num_classes) or not torch.isfinite(logits).all():
        raise ValueError("Invalid late readout")
    return logits, decisions
