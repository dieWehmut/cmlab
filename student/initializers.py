from __future__ import annotations

import math

import torch

from config import Config, is_teacher
from models import Gaussian2DModel, inverse_sigmoid, inverse_softplus


def _build_grid_centers(num_gaussians: int, device: torch.device) -> tuple[torch.Tensor, int]:
    side = int(math.ceil(math.sqrt(num_gaussians)))
    coords = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    ys, xs = torch.meshgrid(coords, coords, indexing="ij")
    centers = torch.stack([xs, ys], dim=-1).reshape(-1, 2)[:num_gaussians]
    return centers, side


def _bilinear_sample(image: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    h, w, _ = image.shape
    x = centers[:, 0] * (w - 1)
    y = centers[:, 1] * (h - 1)

    x0 = torch.floor(x).to(torch.int64).clamp(0, w - 1)
    y0 = torch.floor(y).to(torch.int64).clamp(0, h - 1)
    x1 = (x0 + 1).clamp(0, w - 1)
    y1 = (y0 + 1).clamp(0, h - 1)

    wx = (x - x0.to(x.dtype)).unsqueeze(-1)
    wy = (y - y0.to(y.dtype)).unsqueeze(-1)

    c00 = image[y0, x0]
    c01 = image[y0, x1]
    c10 = image[y1, x0]
    c11 = image[y1, x1]

    c0 = c00 * (1.0 - wx) + c01 * wx
    c1 = c10 * (1.0 - wx) + c11 * wx
    return c0 * (1.0 - wy) + c1 * wy


class RandomGaussianInitializer:
    def __init__(self, config: Config) -> None:
        self.config = config

    def initialize(self, model: Gaussian2DModel, target_image: torch.Tensor | None = None) -> None:
        del target_image
        num_gaussians = model.num_gaussians
        device = model.center_raw.device

        center_init = torch.rand(num_gaussians, 2, device=device)
        sigma_init = 0.01 + 0.01 * torch.rand(num_gaussians, 1, device=device)
        scale_init = sigma_init.repeat(1, 2)
        rotation_init = torch.zeros(num_gaussians, 2, device=device)
        rotation_init[:, 0] = 1.0
        alpha_value = 0.2 if self.config.model.use_alpha else 1.0
        alpha_init = torch.full((num_gaussians, 1), alpha_value, device=device)
        color_init = 0.5 + 0.3 * torch.randn(num_gaussians, 3, device=device)
        color_init = color_init.clamp(0.05, 0.95)

        model.set_raw_parameters(
            center_raw=inverse_sigmoid(center_init),
            scale_raw=inverse_softplus(scale_init),
            rotation_raw=rotation_init,
            alpha_raw=inverse_sigmoid(alpha_init),
            color_raw=inverse_sigmoid(color_init),
        )


class GridGaussianInitializer:
    def __init__(self, config: Config) -> None:
        self.config = config

    def initialize(self, model: Gaussian2DModel, target_image: torch.Tensor | None = None) -> None:
        del target_image
        num_gaussians = model.num_gaussians
        device = model.center_raw.device

        center_init, side = _build_grid_centers(num_gaussians, device=device)
        sigma_value = 0.5 / float(side)
        sigma_init = torch.full((num_gaussians, 1), sigma_value, device=device)
        scale_init = sigma_init.repeat(1, 2)

        rotation_init = torch.zeros(num_gaussians, 2, device=device)
        rotation_init[:, 0] = 1.0

        alpha_value = 0.2 if self.config.model.use_alpha else 1.0
        alpha_init = torch.full((num_gaussians, 1), alpha_value, device=device)

        color_init = 0.5 + 0.3 * torch.randn(num_gaussians, 3, device=device)
        color_init = color_init.clamp(0.05, 0.95)

        model.set_raw_parameters(
            center_raw=inverse_sigmoid(center_init),
            scale_raw=inverse_softplus(scale_init),
            rotation_raw=rotation_init,
            alpha_raw=inverse_sigmoid(alpha_init),
            color_raw=inverse_sigmoid(color_init),
        )


class ImageSampleGaussianInitializer:
    def __init__(self, config: Config) -> None:
        self.config = config

    def initialize(self, model: Gaussian2DModel, target_image: torch.Tensor | None = None) -> None:
        if target_image is None:
            RandomGaussianInitializer(self.config).initialize(model, target_image=None)
            return

        num_gaussians = model.num_gaussians
        device = model.center_raw.device

        center_init, side = _build_grid_centers(num_gaussians, device=device)
        sigma_value = 0.5 / float(side)
        sigma_init = torch.full((num_gaussians, 1), sigma_value, device=device)
        scale_init = sigma_init.repeat(1, 2)

        rotation_init = torch.zeros(num_gaussians, 2, device=device)
        rotation_init[:, 0] = 1.0

        alpha_value = 0.2 if self.config.model.use_alpha else 1.0
        alpha_init = torch.full((num_gaussians, 1), alpha_value, device=device)

        sampled = _bilinear_sample(target_image.to(device), center_init)
        color_init = (sampled + 0.02 * torch.randn_like(sampled)).clamp(0.05, 0.95)

        model.set_raw_parameters(
            center_raw=inverse_sigmoid(center_init),
            scale_raw=inverse_softplus(scale_init),
            rotation_raw=rotation_init,
            alpha_raw=inverse_sigmoid(alpha_init),
            color_raw=inverse_sigmoid(color_init),
        )


class RandomImageSampleGaussianInitializer:
    def __init__(self, config: Config) -> None:
        self.config = config

    def initialize(self, model: Gaussian2DModel, target_image: torch.Tensor | None = None) -> None:
        if target_image is None:
            RandomGaussianInitializer(self.config).initialize(model, target_image=None)
            return

        num_gaussians = model.num_gaussians
        device = model.center_raw.device

        center_init = torch.rand(num_gaussians, 2, device=device)
        
        sigma_init = 0.01 + 0.01 * torch.rand(num_gaussians, 1, device=device)
        scale_init = sigma_init.repeat(1, 2)
        
        rotation_init = torch.zeros(num_gaussians, 2, device=device)
        rotation_init[:, 0] = 1.0
        
        alpha_value = 0.2 if self.config.model.use_alpha else 1.0
        alpha_init = torch.full((num_gaussians, 1), alpha_value, device=device)

        sampled = _bilinear_sample(target_image.to(device), center_init)
        color_init = (sampled + 0.02 * torch.randn_like(sampled)).clamp(0.05, 0.95)

        model.set_raw_parameters(
            center_raw=inverse_sigmoid(center_init),
            scale_raw=inverse_softplus(scale_init),
            rotation_raw=rotation_init,
            alpha_raw=inverse_sigmoid(alpha_init),
            color_raw=inverse_sigmoid(color_init),
        )


def build_initializer(config: Config):
    name = config.initializer.name

    if name == "random_image_sample":
        return RandomImageSampleGaussianInitializer(config)
    if name == "random":
        return RandomGaussianInitializer(config)
    if name == "grid":
        if is_teacher():
            from _teacher_solutions.grid_init import GridGaussianInitializer as TeacherGridGaussianInitializer
            return TeacherGridGaussianInitializer(config)
        return GridGaussianInitializer(config)
    if name == "image_sample":
        if is_teacher():
            from _teacher_solutions.image_sample_init import ImageSampleGaussianInitializer as TeacherImageSampleGaussianInitializer
            return TeacherImageSampleGaussianInitializer(config)
        return ImageSampleGaussianInitializer(config)

    raise ValueError(f"Unknown initializer name: {name}")