from __future__ import annotations

from config import Config


def _build_locked_config(num_steps: int) -> Config:
    config = Config()

    # Locked fields: do not modify these in task 2.
    config.system.seed = 42
    config.target.image_size = 128
    config.model.num_gaussians = 1000
    config.render.bg_color = (0.0, 0.0, 0.0)
    config.train.num_steps = num_steps

    return config


def get_sprint_setting() -> Config:
    config = _build_locked_config(num_steps=100)

    # Task 2A: 100步极速冲刺 (目标 >= 29.5 dB)
    config.loss.name = "mse"
    # 核心王牌：随机位置 + 正确颜色
    config.initializer.name = "random_image_sample"
    config.optimizer.name = "torch_adam"
    
    # 使用基线证明过的最稳学习率 0.05，不再瞎放大！
    config.optimizer.lr = 0.05
    config.scheduler.name = "constant"
    
    config.model.use_anisotropic = True
    config.model.use_alpha = True

    return config


def get_standard_setting() -> Config:
    config = _build_locked_config(num_steps=500)

    # Task 2B: 500步终极质量 (目标 >= 33.5 dB)
    config.loss.name = "mse"
    config.initializer.name = "random_image_sample"
    config.optimizer.name = "torch_adam"
    
    # 使用基线最稳学习率 0.05
    config.optimizer.lr = 0.05
    # 核心降温：后期使用阶梯衰减，让高斯点滑入完美的极小值，冲刺 33.5 dB
    config.scheduler.name = "step_decay"
    
    config.model.use_anisotropic = True
    config.model.use_alpha = True

    return config