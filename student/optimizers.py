from __future__ import annotations

import math

import torch

from config import OptimizerConfig, is_teacher
from models import Gaussian2DModel


def _zero_grad(param_groups: list[dict]) -> None:
    for group in param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad.detach_()
                param.grad.zero_()


def _inv_sqrt_newton_schulz(mat: torch.Tensor, iters: int = 5) -> torch.Tensor:
    n = mat.shape[0]
    eye = torch.eye(n, device=mat.device, dtype=mat.dtype)
    norm = mat.norm()
    if norm.item() == 0.0:
        return eye
    y = mat / norm
    z = eye
    for _ in range(iters):
        t = 0.5 * (3.0 * eye - z @ y)
        y = y @ t
        z = t @ z
    return z / torch.sqrt(norm)


def build_torch_adam(param_groups: list[dict], lr: float) -> torch.optim.Optimizer:
    torch_groups = [{"params": g["params"], "lr": g["lr"], "base_lr": g["base_lr"]} for g in param_groups]
    return torch.optim.Adam(torch_groups, lr=lr)


class StudentSGD:
    def __init__(self, param_groups: list[dict]) -> None:
        self.param_groups = param_groups

    def zero_grad(self) -> None:
        _zero_grad(self.param_groups)

    def step(self) -> None:
        with torch.no_grad():
            for group in self.param_groups:
                lr = float(group["lr"])
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    param.add_(param.grad, alpha=-lr)


class StudentMomentum:
    def __init__(self, param_groups: list[dict]) -> None:
        self.param_groups = param_groups
        self.velocity: dict[int, torch.Tensor] = {}

    def zero_grad(self) -> None:
        _zero_grad(self.param_groups)

    def step(self) -> None:
        momentum = 0.9
        with torch.no_grad():
            for group in self.param_groups:
                lr = float(group["lr"])
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    pid = id(param)
                    v = self.velocity.get(pid)
                    if v is None:
                        v = torch.zeros_like(param)
                        self.velocity[pid] = v
                    v.mul_(momentum).add_(param.grad)
                    param.add_(v, alpha=-lr)


class StudentAdam:
    def __init__(self, param_groups: list[dict]) -> None:
        self.param_groups = param_groups
        self.step_count = 0
        self.state: dict[int, dict[str, torch.Tensor]] = {}

    def zero_grad(self) -> None:
        _zero_grad(self.param_groups)

    def step(self) -> None:
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        self.step_count += 1
        t = self.step_count

        bias_correction1 = 1.0 - beta1 ** t
        bias_correction2 = 1.0 - beta2 ** t

        with torch.no_grad():
            for group in self.param_groups:
                lr = float(group["lr"])
                step_size = lr * math.sqrt(bias_correction2) / bias_correction1

                for param in group["params"]:
                    if param.grad is None:
                        continue

                    pid = id(param)
                    state = self.state.get(pid)
                    if state is None:
                        state = {
                            "m": torch.zeros_like(param),
                            "v": torch.zeros_like(param),
                        }
                        self.state[pid] = state

                    m = state["m"]
                    v = state["v"]
                    grad = param.grad

                    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = v.sqrt().add_(eps)
                    param.addcdiv_(m, denom, value=-step_size)


class StudentAdamW:
    def __init__(self, param_groups: list[dict]) -> None:
        self.param_groups = param_groups
        self.step_count = 0
        self.state: dict[int, dict[str, torch.Tensor]] = {}

    def zero_grad(self) -> None:
        _zero_grad(self.param_groups)

    def step(self) -> None:
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        weight_decay = 1e-2

        self.step_count += 1
        t = self.step_count

        bias_correction1 = 1.0 - beta1 ** t
        bias_correction2 = 1.0 - beta2 ** t

        with torch.no_grad():
            for group in self.param_groups:
                lr = float(group["lr"])
                step_size = lr * math.sqrt(bias_correction2) / bias_correction1

                for param in group["params"]:
                    if param.grad is None:
                        continue

                    param.mul_(1.0 - lr * weight_decay)

                    pid = id(param)
                    state = self.state.get(pid)
                    if state is None:
                        state = {
                            "m": torch.zeros_like(param),
                            "v": torch.zeros_like(param),
                        }
                        self.state[pid] = state

                    m = state["m"]
                    v = state["v"]
                    grad = param.grad

                    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = v.sqrt().add_(eps)
                    param.addcdiv_(m, denom, value=-step_size)


class StudentMuon:
    def __init__(self, param_groups: list[dict]) -> None:
        self.param_groups = param_groups
        self.buffers: dict[int, torch.Tensor] = {}

    def zero_grad(self) -> None:
        _zero_grad(self.param_groups)

    def step(self) -> None:
        beta = 0.95
        eps = 1e-6

        with torch.no_grad():
            for group in self.param_groups:
                lr = float(group["lr"])
                for param in group["params"]:
                    if param.grad is None:
                        continue

                    pid = id(param)
                    buf = self.buffers.get(pid)
                    if buf is None:
                        buf = torch.zeros_like(param)
                        self.buffers[pid] = buf

                    buf.mul_(beta).add_(param.grad)

                    update = buf
                    if update.ndim == 2 and update.shape[1] > 1:
                        gmat = update
                        d = gmat.shape[1]
                        a = gmat.t() @ gmat
                        a = a + eps * torch.eye(d, device=a.device, dtype=a.dtype)
                        inv_sqrt = _inv_sqrt_newton_schulz(a, iters=5)
                        ortho = gmat @ inv_sqrt
                        scale = update.norm() / (ortho.norm() + 1e-12)
                        update = ortho * scale

                    param.add_(update, alpha=-lr)


def build_optimizer(model: Gaussian2DModel, config: OptimizerConfig):
    name = config.name
    base_lr = config.lr
    param_groups = model.get_param_groups(base_lr, config.param_groups)

    if name == "torch_adam":
        return build_torch_adam(param_groups=param_groups, lr=base_lr)

    if name == "student_sgd":
        if is_teacher():
            from _teacher_solutions.student_optimizers import StudentSGD as TeacherStudentSGD
            return TeacherStudentSGD(param_groups=param_groups)
        return StudentSGD(param_groups=param_groups)

    if name == "student_momentum":
        if is_teacher():
            from _teacher_solutions.student_optimizers import StudentMomentum as TeacherStudentMomentum
            return TeacherStudentMomentum(param_groups=param_groups)
        return StudentMomentum(param_groups=param_groups)

    if name == "student_adam":
        if is_teacher():
            from _teacher_solutions.student_optimizers import StudentAdam as TeacherStudentAdam
            return TeacherStudentAdam(param_groups=param_groups)
        return StudentAdam(param_groups=param_groups)

    if name == "student_adamw":
        if is_teacher():
            from _teacher_solutions.student_optimizers import StudentAdamW as TeacherStudentAdamW
            return TeacherStudentAdamW(param_groups=param_groups)
        return StudentAdamW(param_groups=param_groups)

    if name == "student_muon":
        if is_teacher():
            from _teacher_solutions.student_optimizers import StudentMuon as TeacherStudentMuon
            return TeacherStudentMuon(param_groups=param_groups)
        return StudentMuon(param_groups=param_groups)

    raise ValueError(f"Unknown optimizer name: {name}")
