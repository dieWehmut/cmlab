from __future__ import annotations

import math
from typing import Callable

from config import SchedulerConfig, is_teacher


def constant_schedule(step: int, total_steps: int) -> float:
    return 1.0


def cosine_schedule(step: int, total_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    step = max(0, min(step, total_steps))
    return 0.5 * (1.0 + math.cos(math.pi * (step / total_steps)))


def warmup_cosine_schedule(step: int, total_steps: int) -> float:
    if total_steps <= 0:
        return 1.0

    warmup_steps = max(1, int(0.1 * total_steps))
    if step <= warmup_steps:
        return max(0.0, min(1.0, step / warmup_steps))

    remain = max(1, total_steps - warmup_steps)
    progress = (step - warmup_steps) / remain
    progress = max(0.0, min(1.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def step_decay_schedule(step: int, total_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    step_size = max(1, total_steps // 3)
    gamma = 0.5
    k = max(0, (step - 1) // step_size)
    return gamma ** k


def build_scheduler(config: SchedulerConfig) -> Callable[[int, int], float]:
    name = config.name

    if name == "constant":
        return constant_schedule

    if is_teacher():
        from _teacher_solutions.schedulers import build_teacher_scheduler
        return build_teacher_scheduler(config)

    if name == "cosine":
        return cosine_schedule
    if name == "warmup_cosine":
        return warmup_cosine_schedule
    if name == "step_decay":
        return step_decay_schedule

    raise ValueError(f"Unknown scheduler name: {name}")
