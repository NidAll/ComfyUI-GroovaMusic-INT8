"""Flow solver for one latent patch: time grid, guidance and the two integration rules."""

import math

import torch

GUIDANCE_SWITCH = 0.5  # rescaled CFG on the noisy half of the (unwarped) time axis, projected guidance on the clean half
HOLD = 1 / 40  # the reference sampler spends its first of 40 steps without moving
GRID_POWER = 2.5  # multistep: t = s ** 2.5 over an even s. One step of 0.025 errs 50 times more near the data than halfway


def sway(u):
    """Uniform to sway-warped time, as the reference: small steps near the noise, the largest ones near the data."""
    return u + math.cos(math.pi / 2 * u) - 1 + u


def schedule(steps, sampler):
    """List of (t, step size, projected guidance?), one entry per model evaluation of a patch.

    euler: the reference grid, which makes steps - 1 evaluations. multistep: the same start and guidance switch, then
    steps evaluations that get closer together towards the data.
    """
    if sampler == "euler":
        hold = max(1, int((steps + 1) * 0.04))
        times = [sway(1 - i / steps) for i in range(hold, steps + 1)]
        projected = [i >= int(steps * GUIDANCE_SWITCH) for i in range(hold, steps)]
    else:
        times = [sway(1 - HOLD) * (1 - i / steps) ** GRID_POWER for i in range(steps + 1)]
        projected = [t <= sway(GUIDANCE_SWITCH) for t in times[:-1]]
    return [(t, t - after, flag) for t, after, flag in zip(times, times[1:], projected)]


def dot(a, b):
    return (a * b).sum((1, 2), keepdim=True)


def rescaled_cfg(cond, uncond, cfg):
    """CFG-Zero*: the unconditional velocity is first scaled onto the conditional one."""
    base = uncond * (dot(cond, uncond) / (dot(uncond, uncond) + 1e-8))
    return base + cfg * (cond - base)


def projected_cfg(cond, difference, cfg):
    """APG: only the part of the guidance that is orthogonal to the conditional velocity."""
    return cond + (cfg - 1) * (difference - cond * (dot(difference, cond) / (dot(cond, cond) + 1e-12)))


def solve(velocities, x, plan, cfg, sampler):
    """Integrate x [B, P, C] from noise to data. velocities(i, x) gives the conditional and, if cfg != 1, the unconditional branch.

    euler follows the reference exactly, with its guidance momentum of -0.5. That momentum settles at 2/3 of the plain
    difference, so multistep uses 2/3 directly: the velocity then depends on (x, t) alone, and a second-order
    Adams-Bashforth rule with variable steps gets closer to the exact solution in far fewer evaluations.
    """
    momentum = before = None
    for i, (_, dt, projected) in enumerate(plan):
        cond, uncond = velocities(i, x)
        if cfg == 1:
            v = cond
        elif not projected:
            v = rescaled_cfg(cond, uncond, cfg)
        elif sampler == "euler":
            momentum = cond - uncond if momentum is None else torch.add(cond - uncond, momentum, alpha=-0.5)
            v = projected_cfg(cond, momentum, cfg)
        else:
            v = projected_cfg(cond, (cond - uncond) / 1.5, cfg)
            if before is not None and not plan[i - 1][2]:  # first projected step: restate the last velocity the same way
                before = projected_cfg(before_cond, (before_cond - before_uncond) / 1.5, cfg)
        if sampler == "euler" or before is None:
            x = torch.sub(x, v, alpha=dt)
        else:
            ratio = dt / (2 * plan[i - 1][1])
            x = x - dt * ((1 + ratio) * v - ratio * before)
        before, before_cond, before_uncond = v, cond, uncond
    return x
