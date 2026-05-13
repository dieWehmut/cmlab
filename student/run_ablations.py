import os
import sys
from pathlib import Path

# 将项目根目录加入环境变量，以便脚本能够导入根目录的 config 和 train
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from train import train
from config import Config

def run_experiment(exp_name, config_modifier):
    print("\n" + "="*50)
    print(f"🚀 开始实验: {exp_name}")
    print("="*50)
    
    # 每次实验都从默认基线 (Baseline) 重新初始化 Config
    cfg = Config()
    
    # 根据实验需求修改配置 (控制变量)
    config_modifier(cfg)
    
    # 为当前实验设置独立的输出文件夹
    cfg.system.output_dir = f"outputs_ablations/{exp_name}"
    
    # 【可选加速优化】生成视频比较慢。如果你写报告只需要最终图片和 loss 曲线，可以设为 False
    # cfg.train.save_video = False 
    
    # 执行训练
    train(cfg)

def main():
    # ---------------------------------------------------------
    # 1.2A Loss 实验 (默认基线是 mse)
    # 注意：这里假设你实现了 l1 和 charbonnier，如果你的名字不同请自行修改
    # ---------------------------------------------------------
    def mod_loss_l1(cfg): cfg.loss.name = "l1"
    def mod_loss_charbonnier(cfg): cfg.loss.name = "charbonnier"
    
    run_experiment("1.2A_loss_l1", mod_loss_l1)
    run_experiment("1.2A_loss_charbonnier", mod_loss_charbonnier)

    # ---------------------------------------------------------
    # 1.2B 初始化策略实验 (默认基线是 random)
    # ---------------------------------------------------------
    def mod_init_grid(cfg): cfg.initializer.name = "grid"
    def mod_init_img(cfg): cfg.initializer.name = "image_sample"
    
    run_experiment("1.2B_init_grid", mod_init_grid)
    run_experiment("1.2B_init_image_sample", mod_init_img)

    # ---------------------------------------------------------
    # 1.2C 优化器实验 (默认基线是 torch_adam)
    # ---------------------------------------------------------
    optimizers = ["student_sgd", "student_momentum", "student_adam", "student_adamw", "student_muon"]
    for opt in optimizers:
        # 使用 lambda 闭包来传递参数
        run_experiment(f"1.2C_opt_{opt}", lambda c, o=opt: setattr(c.optimizer, 'name', o))

    # ---------------------------------------------------------
    # 1.2D 模型设计实验 (默认基线是 D4: True, True)
    # ---------------------------------------------------------
    def mod_d1(cfg): cfg.model.use_anisotropic = False; cfg.model.use_alpha = False
    def mod_d2(cfg): cfg.model.use_anisotropic = True;  cfg.model.use_alpha = False
    def mod_d3(cfg): cfg.model.use_anisotropic = False; cfg.model.use_alpha = True
    
    run_experiment("1.2D_model_D1_FF", mod_d1)
    run_experiment("1.2D_model_D2_TF", mod_d2)
    run_experiment("1.2D_model_D3_FT", mod_d3)

    # ---------------------------------------------------------
    # 1.2E 学习率调度器实验 (默认基线是 constant)
    # ---------------------------------------------------------
    schedulers = ["cosine", "warmup_cosine", "step_decay"]
    for sch in schedulers:
        run_experiment(f"1.2E_scheduler_{sch}", lambda c, s=sch: setattr(c.scheduler, 'name', s))

    print("\n🎉 所有消融实验已完成！结果保存在 outputs_ablations/ 文件夹下。")

if __name__ == "__main__":
    main()