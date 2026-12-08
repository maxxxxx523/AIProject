# MNIST DCGAN：手写数字生成

基于**本地 MNIST 原始 IDX 文件**训练的 DCGAN，可直接生成 28×28 的手写数字图片。训练过程**无需联网下载数据**，并针对 GAN 常见的不稳定、模式崩溃、判别器过强等问题做了针对性设计。

![最终生成结果](outputs/final_samples.png)

## 快速开始

```bash
# 依赖：PyTorch + NumPy + Matplotlib（详见 requirements.txt）
python -m pip install -r requirements.txt

# 训练（默认 50 epoch，自动使用 CUDA）
python gan_mnist.py

# 用训练好的生成器采样 100 张数字
python generate.py --checkpoint outputs/checkpoints/generator.pt --num 100
```

数据目录默认为项目下的 `MNIST/`，脚本会直接读取：

```
MNIST/raw/train-images-idx3-ubyte
MNIST/raw/train-labels-idx1-ubyte
```

若数据放在别处，使用 `--data-dir <包含 raw/ 的目录>` 指定。训练产物全部写入 `outputs/`：

| 文件 | 说明 |
|---|---|
| `outputs/final_samples.png` | 最终 100 张生成数字（10×10） |
| `outputs/fixed_noise_samples.png` | 最后一轮固定噪声生成的 64 张图 |
| `outputs/progress.png` | 关键 epoch 使用**同一组**噪声的生成结果对比（自动抽取 ≤10 行） |
| `outputs/loss_curve.png` | D/G 损失、判别准确率、多样性曲线 |
| `outputs/metrics.csv` | 每个 epoch 的详细指标 |
| `outputs/samples/epoch_XXX.png` | 每个 epoch 的固定噪声采样图 |
| `outputs/checkpoints/last.pt` | 断点续训检查点（含优化器状态） |
| `outputs/checkpoints/epoch_XXX.pt` | 每 10 epoch 的完整检查点，便于挑选目测最佳的一版 |
| `outputs/checkpoints/generator.pt` | 仅生成器权重，供推理使用 |

## 六条注意事项的落实

| # | 建议 | 本项目的实现 |
|---|---|---|
| 1 | Adam 的 `betas=(0.5, 0.999)` | 生成器与判别器均使用 `Adam(lr=..., betas=(0.5, 0.999))`；G lr=`2e-4`，D lr=`1.5e-4` |
| 2 | 每 2–3 次 D 再训练 1 次 G | `--n-critic 2`：每个 batch 先更新判别器 2 次（每次重新采样 fake），再更新生成器 1 次；可改为 3 |
| 3 | Dropout + 标签平滑 | 判别器每个卷积块后接 `Dropout2d(0.2)`；真实标签用单边平滑 `0.9`，fake 标签为 `0.0` |
| 4 | 生成器输出层不加 BatchNorm | 生成器最后一层为 `Conv2d(64, 1, 3, 1, 1) -> Tanh`，其前后均无 BatchNorm；BN 只出现在前面的反卷积块中 |
| 5 | 判别器学习率略低于生成器 | `d_lr=1.5e-4 < g_lr=2e-4`；并在训练进度达到 60% 时把 D 的 lr 再减半（`--d-lr-decay-at 0.6`） |
| 6 | 固定噪声做可视化监控 | 训练开始时采样一次 `fixed_z`（64×100），每个 epoch 都用它生成图像并保存；同时记录样本多样性指标 |

## 网络结构

**生成器 G**（输入 100 维噪声，输出 28×28×1，取值 `[-1, 1]`）：

```
Linear(100 -> 256×7×7) -> reshape 256×7×7 -> BN -> ReLU
ConvTranspose2d(256 -> 128, k=4, s=2, p=1) -> BN -> ReLU      # 14×14
ConvTranspose2d(128 -> 64,  k=4, s=2, p=1) -> BN -> ReLU      # 28×28
Conv2d(64 -> 1, k=3, s=1, p=1) -> Tanh                        # 无 BN
```

**判别器 D**（输入 28×28×1，输出 1 个 logit）：

```
Conv2d(1 -> 64,   k=4, s=2, p=1) -> LeakyReLU(0.2) -> Dropout2d(0.2)   # 14×14
Conv2d(64 -> 128, k=4, s=2, p=1) -> BN -> LeakyReLU(0.2) -> Dropout2d  # 7×7
Conv2d(128 -> 256,k=4, s=2, p=1) -> BN -> LeakyReLU(0.2) -> Dropout2d  # 3×3
Flatten -> Linear(256×3×3 -> 1)
```

权重使用 DCGAN 的 `N(0, 0.02)` 初始化，BatchNorm 的缩放参数用 `N(1, 0.02)`。参数量：G `1,923,969`，D `659,905`（合计约 2.6M），在 8 GB 显存上训练很轻松。

## 训练策略与监控

- **损失函数**：`BCEWithLogitsLoss`，数值更稳定；真实标签做单边平滑（0.9），生成器目标为 1.0。
- **优化器**：Adam，`betas=(0.5, 0.999)`。beta1 取 0.5 可以显著减少动量带来的震荡。
- **平衡策略**：D 每个 batch 更新 2 次、G 更新 1 次；D 的学习率更低，并在训练进度达到 60% 时减半，避免判别器过早“碾压”生成器。
- **多样性监控**：对固定的 64 张生成图计算两两 L1 距离（逐像素、归一化到 `[0,1]`），得到 `diversity`。若生成器发生模式崩溃，样本趋于相同，该值会快速下降。
- **训练日志**：`metrics.csv` 记录 `d_loss / g_loss / d_real / d_fake / d_real_acc / d_fake_acc / diversity / g_lr / d_lr / time_s`。

> 注意：GAN 的两个损失并没有“越低越好”的绝对标准。健康训练中 D 和 G 的损失通常在一个区间内来回拉扯；判断质量应结合固定噪声图、多样性和肉眼观察，而不是只看 loss。

## 训练结果

- 训练配置：50 epoch，batch size 128，`n_critic=2`，seed 42。
- 在 RTX 5060 Laptop GPU（8 GB）上实测 10.8–19.6 秒/epoch，50 epoch 合计约 646 秒（约 10.8 分钟）。
- 最终指标（epoch 50）：D loss `0.563`，G loss `1.374`；D 将真实/生成样本判为真的比例 `0.64 / 0.20`（即 `d_real_acc / d_fake_acc`，生成样本这一项越低说明 D 越能识破 fake），`diversity = 0.161`。
- 最终生成效果见顶部图片；训练过程中同一组噪声的演化见：

![固定噪声随 epoch 的演化](outputs/progress.png)

![损失与多样性曲线](outputs/loss_curve.png)

观察结论：

- 第 1 个 epoch 仍以噪声为主，约 5–10 个 epoch 后数字轮廓已经可以辨认，之后笔画逐渐变干净；
- 固定噪声的 64 张图覆盖 0–9 多种数字，`diversity` 全程保持在 `0.156–0.174`，**未出现模式崩溃**；
- D 将生成样本判为真的比例从 `0.07` 升到 `0.20`（D 对 fake 的识别率从约 93% 降到 80%），G loss 从 `2.17` 降到 `1.37`；第 30 epoch 降低 D 学习率后 G loss 继续下降，但部分样本出现笔画断裂/伪影。GAN 后期并非“越训越好”，实际使用时可以保留多个 checkpoint 做目测选择。

## 常用命令

```bash
# 训练 80 epoch，每 3 次 D 更新 1 次 G
python gan_mnist.py --epochs 80 --n-critic 3

# 从检查点继续训练到 80 epoch
python gan_mnist.py --epochs 80 --resume outputs/checkpoints/last.pt

# 关闭判别器学习率后期衰减
python gan_mnist.py --d-lr-decay-at 0

# 只生成 64 张图（使用随机噪声）
python generate.py --num 64 --seed 7 --out outputs/generated_64.png
```

主要参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--epochs` | 50 | 训练轮数 |
| `--batch-size` | 128 | batch size |
| `--z-dim` | 100 | 噪声维度 |
| `--n-critic` | 2 | 每个 batch 的 D 更新次数 |
| `--g-lr` / `--d-lr` | `2e-4` / `1.5e-4` | G/D 学习率 |
| `--beta1` / `--beta2` | 0.5 / 0.999 | Adam 参数 |
| `--dropout` | 0.2 | 判别器 Dropout 概率 |
| `--real-label` | 0.9 | 真实标签平滑值 |
| `--d-lr-decay-at` | 0.6 | 训练到该比例时衰减 D 的 lr，`<=0` 关闭 |
| `--d-lr-decay-factor` | 0.5 | D lr 衰减系数 |
| `--resume` | 无 | 从 `last.pt` 继续训练 |

## 调参建议

1. **出现模式崩溃**（固定噪声图越来越像、`diversity` 骤降）：
   - 把 `--n-critic` 从 2 提到 3，让判别器更强，逼迫生成器探索；
   - 把 `--dropout` 提到 0.3，或把 `--d-lr` 再降低；
   - 也可以增大 `--z-dim`（如 128）或给生成器加宽通道。
2. **判别器过强**（G loss 长期不降、`d_fake_acc` 接近 1.0）：
   - 降低 `--n-critic` 到 1，或降低 `--d-lr`；
   - 保持标签平滑，必要时把真实标签降到 0.85。
3. **生成图灰暗、对比度低**：
   - 确认生成器最后是 `Tanh` 且**没有** BatchNorm（本实现已保证）；
   - 检查数据是否归一化到 `[-1, 1]`，而不是 `[0, 1]`。
4. **出现棋盘格伪影**：
   - 使用 `kernel=4, stride=2, padding=1` 的反卷积（本实现已采用），或改用 `Upsample + Conv2d`；
   - 增加训练轮数、适当增大生成器容量。
5. **显存不足**：把 `--batch-size` 降到 64，并保持 `n_critic` 不变。

## 条件生成：输入数字，生成对应图片

`cgan_mnist.py` 是条件 DCGAN：生成器把 `z` 与数字标签 embedding 拼接，判别器把标签 embedding 重塑成一张 28×28 的 label map，作为额外输入通道。因此同一组噪声可以按指定数字生成。

当前 `outputs_cgan/` 中的权重来自第 9 epoch（按需求停止训练，未再重跑）：

```bash
# 交互式：运行后按提示输入 0-9
python generate_digit.py

# 直接指定数字和数量
python generate_digit.py --digit 7 --num 10
python generate_digit.py --digit 3 --num 20 --out outputs_cgan/digit_3.png
```

`--num` 默认 10，默认输出到 `outputs_cgan/digit_<数字>.png`。如果之后想继续训练条件模型：

```bash
# 从第 9 epoch 的检查点继续训练到 50 epoch（不需要时忽略）
python cgan_mnist.py --epochs 50 --resume outputs_cgan/checkpoints/last.pt
```

## 文件结构

```
GAN_minist/
├── gan_mnist.py          # 无条件 GAN：数据加载、模型、训练、可视化、CLI
├── generate.py           # 无条件 GAN 采样
├── cgan_mnist.py         # 条件 GAN：训练与按数字可视化
├── generate_digit.py     # 输入数字，生成对应图片
├── requirements.txt
├── README.md
├── MNIST/raw/            # 原始 IDX 数据（本地读取，无需联网）
├── outputs/              # 无条件 GAN 训练产物
└── outputs_cgan/         # 条件 GAN 权重、样本与按数字生成结果
```

## 参考

- Radford et al., *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks* (DCGAN), 2015.
- Heusel et al., *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium* (TTUR), 2017.
- Salimans et al., *Improved Techniques for Training GANs*（单边标签平滑）, 2016.
