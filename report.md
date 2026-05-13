# 计算方法实验

## 实验环境与基线配置

**默认基线配置**：
- **目标图像**：`r1_flamingo_128.png` (分辨率 128x128)
- **高斯数量**：1000
- **迭代步数**：200
- **默认参数**：Loss=`mse`, Initializer=`random`, Optimizer=`torch_adam`, Scheduler=`constant`, 模型开关=`use_anisotropic=True`, `use_alpha=True`

---

## 实验过程

### 1.1 运行默认基线，确认训练流程与输出结果正常

```text
D:\project\cm2026_pr1>python train.py
D:\software\python3.10\lib\site-packages\transformers\utils\generic.py:441: UserWarning: torch.utils._pytree._register_pytree_node is deprecated. Please use torch.utils._pytree.register_pytree_node instead.
  _torch_pytree._register_pytree_node(
Device: cpu
Image size: 128x128
Number of Gaussians: 1000
Use anisotropic: True
Use alpha: True
Target generator: image
Initializer: random
Optimizer: torch_adam
Scheduler: constant
Loss: mse
Save video: True
step=0001  loss=0.086541
step=0020  loss=0.006842
...
step=0200  loss=0.000868
IMAGEIO FFMPEG_WRITER WARNING: input image is not divisible by macro_block_size=16...
Saved optimization animation to: D:\project\cm2026_pr1\outputs\optimization.mp4
Final evaluation: MSE=0.00086812, MAE=0.02007565, PSNR=30.6142 dB
Saved outputs to: D:\project\cm2026_pr1\outputs
```
*基线结果：PSNR 达到了 30.61 dB，渲染流程与环境配置正常。*

![Baseline Comparison](./outputs/comparison.png)

---

### 1.2 消融实验

#### 1.2A Loss 函数

**1. 结果数据**
| Loss 类型 | PSNR (dB) | MSE | MAE |
| --- | --- | --- | --- |
| mse (默认基线) | **30.6142** | **0.000868** | 0.020076 |
| l1 | 29.9270 | 0.001017 | 0.019406 |
| charbonnier | 29.9176 | 0.001019 | **0.019115** |

**2. 可视化对比**
![Loss L1 Comparison](./outputs_ablations/1.2A_loss_l1/comparison.png)
*(图：L1 Loss 最终重建结果及绝对误差图)*

**3. 分析与讨论**
- **指标差异原因**：MSE 损失函数直接对应了 PSNR 的计算公式（$PSNR = 10 \log_{10}(1/MSE)$），因此以 MSE 为目标的优化能获得最高的 PSNR。相反，L1 和 Charbonnier（平滑L1）优化的是绝对误差，因此它们的 MAE 指标明显优于 MSE 基线。
- **视觉与收敛性**：MSE 对较大的误差（如孤立的异常像素）惩罚极大，导致模型倾向于表现出全局平滑的“均值”效果。L1 和 Charbonnier 在边缘和突变区域具有更好的包容性，能够促使高斯点更好地拟合特定纹理而不是被异常点拉扯。

#### 1.2B 初始化策略

**1. 结果数据**
| 初始化方法 | PSNR (dB) | MSE | MAE | Step 1 Loss (前程收敛速度) |
| --- | --- | --- | --- | --- |
| random (默认) | **30.6142** | 0.000868 | 0.020076 | 0.086541 |
| grid | 30.4200 | 0.000908 | 0.020301 | 0.076722 |
| image_sample | 29.9843 | 0.001004 | 0.021536 | **0.073228** |

**2. 可视化对比**
![Image Sample Loss Curve](./outputs_ablations/1.2B_init_image_sample/loss_curve.png)
*(图：图像采样初始化的 Loss 曲线，起始点极低)*

**3. 分析与讨论**
- **收敛速度优势**：观察第一步的 Loss，`image_sample` 初始化（0.073）远低于 `random`（0.086）。因为图像采样初始化直接提取了目标图像的颜色信息赋予对应位置的高斯，优化器只需微调其位置和形状，跳过了从随机颜色逼近目标的艰难过程，极大地加速了早期的收敛。
- **最终 PSNR 反而下降的原因**：默认配置的较大恒定学习率（$5\times 10^{-2}$）是针对 `random` 设计的。`image_sample` 在初期就到达了较优的局部解，如果在后期依然使用极大的学习率，会导致高斯发生震荡甚至越过极小值点。因此，高质量的初始化策略往往需要配合更小的基础学习率才能发挥最大威力。

#### 1.2C 优化器

**1. 结果数据**
| 优化器 | PSNR (dB) | MAE | 收敛状态 |
| --- | --- | --- | --- |
| torch_adam (对照) | 30.6142 | 0.020076 | 正常收敛 |
| student_adam | **30.6128** | 0.020008 | 正常收敛 (与对照组表现一致) |
| student_adamw | 30.2436 | 0.020605 | 正常收敛 |
| student_sgd | 10.6771 | 0.204689 | 未收敛 / 极慢 |
| student_momentum| 11.0496 | 0.197028 | 未收敛 / 极慢 |
| student_muon | 11.3363 | 0.191511 | 震荡严重 / 不适配 |

**2. 可视化对比**
![Student Adam Comparison](./outputs_ablations/1.2C_opt_student_adam/comparison.png)
*(图：Student Adam 优化器重建效果，肉眼无损复现 PyTorch 官方实现)*

**3. 分析与讨论**
- **正确性**：`student_adam` 取得的结果与官方实现几乎无异，验证了代码实现的准确性。
- **SGD 的失效分析**：2DGS 是一个典型的高维非线性优化问题，且不同维度的参数（坐标、颜色、缩放等）梯度尺度差异极其悬殊。SGD 采用统一步长，导致在颜色上步长正好时，位置更新却过慢或过快。Adam 通过二阶动量为每个参数自适应缩放了学习率，完美解决了该问题。
- **Muon 优化器的局限**：Muon 的核心是针对大型神经网络中的隐层权重矩阵进行 Newton-Schulz 正交化。本实验中高斯的参数形状为 `[N, 2]` 或 `[N, 3]`，几乎没有正交化的数学意义和空间，强行应用反而扰乱了正确的梯度下降方向。

#### 1.2D 模型设计

**1. 结果数据**
| 组合编号 | use_anisotropic | use_alpha | PSNR (dB) | 现象说明 |
| --- | --- | --- | --- | --- |
| D1 | False | False | 26.6715 | 各向同性 (圆) + 不透明 |
| D3 | False | True | 27.7315 | 各向同性 (圆) + 透明混合 |
| D2 | True | False | 28.2610 | 各向异性 (椭圆) + 不透明 |
| D4 (默认)| True | True | **30.6142** | 各向异性 (椭圆) + 透明混合 |

**2. 可视化对比**
![D1 Comparison](./outputs_ablations/1.2D_model_D1_FF/comparison.png)
*(图：D1 设置（无各向异性，无透明度）重建图，出现明显的生硬圆形边界)*

**3. 分析与讨论**
- **各向异性的贡献 (+1.59 dB)**：对比 D1(26.67) 与 D2(28.26)，各向异性允许高斯形变为细长的椭圆。在拟合火烈鸟颈部边缘等线状特征时，一个细长椭圆的效果远超多个正圆形的堆叠，极大降低了拟合的几何限制。
- **透明度 Alpha 的贡献 (+1.06 dB)**：对比 D1 与 D3(27.73)，Alpha 通道允许色彩进行柔和的 Alpha Compositing。不透明的高斯容易产生相互遮挡的锯齿斑块，而透明高斯能够通过层叠渲染产生平滑的颜色过渡。
- **互补性**：D4 (True, True) 的 PSNR (30.61) 远大于两项技术的独立增益之和。两者结合后，半透明的细长椭圆成为了渲染平滑纹理的完美基元，这充分说明两者在模型表达力上是高度互补的。

#### 1.2E 学习率调度器

**1. 结果数据**
| 调度器 | PSNR (dB) | MSE |
| --- | --- | --- |
| constant (默认) | **30.6142** | **0.000868** |
| step_decay | 29.4798 | 0.001127 |
| cosine | 28.9763 | 0.001266 |
| warmup_cosine | 28.4321 | 0.001435 |

**2. 可视化对比**
![Cosine Scheduler Curve](./outputs_ablations/1.2E_scheduler_cosine/loss_curve.png)
*(图：Cosine 调度器 Loss 曲线，可见在中后期 Loss 下降几乎停滞)*

**3. 分析与讨论**
- **反常识现象分析**：在深度学习（如 CNN 训练）中，通常必须使用衰减策略（如 Cosine 或 Step）来抑制 Mini-batch 带来的梯度噪声，使模型后期稳定在极小值。但在本实验中，采用了 **全图渲染 (Full-batch)** 计算梯度，不存在随机采样的噪声。
- **Adam的自适应覆盖与步数限制**：Adam 优化器自身已具备减小后期步长的能力。此外，200步的迭代次数极其短暂，高斯点需要保持足够的移动速度（学习率）以漂移到画面的正确位置。此时强行引入 Cosine 或 Step decay 使学习率过早衰减，会导致大量高斯停在中途无法收敛，反而降低了画面的最终 PSNR 质量。