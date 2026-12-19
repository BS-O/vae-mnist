# VAE 图像生成入门：从 MNIST 到 CIFAR-10

用 PyTorch 实现一个简单的 **VAE（Variational Autoencoder，变分自编码器）**，在 MNIST 手写数字（灰度）和 CIFAR-10（彩色）上训练并生成新图像。适合作为生成模型的第一份可运行代码。

## 项目结构

```
vae-mnist/
├── train_vae.py            # 在 MNIST 上训练 VAE（28x28 灰度）
├── train_vae_cifar.py      # 在 CIFAR-10 上训练 VAE（32x32 彩色）
├── outputs/                # MNIST 训练结果与模型
│   ├── generated.png       # 随机采样生成的 64 张数字图
│   ├── reconstructions.png # 上排原图 / 下排重建图
│   ├── interpolation.png   # 潜在空间插值（数字渐变）
│   ├── samples_epoch01.png ... samples_epoch10.png
│   └── vae.pth             # 训练好的权重
├── outputs_cifar/          # CIFAR-10 训练结果与模型
│   ├── generated.png       # 随机采样生成的 64 张彩色图
│   ├── reconstructions.png # 上排原图 / 下排重建图
│   ├── interpolation.png   # 潜在空间插值
│   ├── samples_epoch01.png ... samples_epoch10.png
│   └── vae_cifar.pth       # 训练好的权重
├── .gitignore
└── README.md
```

> 数据集（MNIST / CIFAR-10）不会提交到仓库，脚本首次运行会自动下载到 `data/`。

## 环境依赖

```bash
pip install torch torchvision
```

- Python 3.10+（本仓库在 Python 3.14 + PyTorch 2.15 CPU 下验证）
- CPU 即可训练；有 CUDA 显卡会自动使用 GPU

## 快速开始

### 1. 训练 MNIST VAE

```bash
python train_vae.py --epochs 10
```

常用参数：`--epochs`、`--latent-dim`（默认 16）、`--batch-size`（默认 128）、`--lr`（默认 1e-3）、`--out-dir`（默认 `./outputs`）。

### 2. 训练 CIFAR-10 彩色 VAE

```bash
python train_vae_cifar.py --epochs 10
```

常用参数：`--epochs`、`--latent-dim`（默认 32）、`--batch-size`、`--lr`、`--out-dir`（默认 `./outputs_cifar`）。

### 3. 加载已训练模型生成新图

```python
import torch
from train_vae import VAE

ckpt = torch.load("outputs/vae.pth", weights_only=True)
model = VAE(latent_dim=ckpt["latent_dim"])
model.load_state_dict(ckpt["model_state"])
model.eval()

with torch.no_grad():
    z = torch.randn(64, ckpt["latent_dim"])
    imgs = model.decode(z)          # [64, 1, 28, 28]，取值 [0, 1]

from torchvision.utils import save_image
save_image(imgs, "my_samples.png", nrow=8)
```

## 模型结构

### MNIST 版（`train_vae.py`）

- 输入：`1 x 28 x 28` 灰度图
- 编码器：`Conv2d(1→16, stride 2)` → `Conv2d(16→32, stride 2)` → `Flatten` → `Linear(1568→128)` → 两个头分别输出 `mu`、`logvar`（维度 16）
- 重参数化：`z = mu + std * eps`，`eps ~ N(0, I)`
- 解码器：`Linear(16→32*7*7)` → 两次 `ConvTranspose2d` 上采样回 `1 x 28 x 28` + `Sigmoid`
- 损失：`BCE 重建损失（sum） + KL 散度`
- 参数量：241,185

### CIFAR-10 版（`train_vae_cifar.py`）

- 输入：`3 x 32 x 32` RGB 图
- 编码器：3 层 stride-2 卷积（带 BatchNorm）→ `Linear(1024→256)` → `mu / logvar`（维度 32）
- 解码器：`Linear(32→64*4*4)` → 3 层转置卷积（带 BatchNorm）→ `Sigmoid`
- 训练时使用随机水平翻转做数据增强
- 损失同上

## 训练结果

### MNIST（CPU，10 轮，约 21 分钟）

| Epoch | 总损失 | 重建损失 | KL |
|---|---|---|---|
| 01 | 1.60 | 1.48 | 0.11 |
| 03 | 0.93 | 0.75 | 0.18 |
| 05 | 0.87 | 0.69 | 0.18 |
| 08 | 0.85 | 0.66 | 0.19 |
| 10 | **0.84** | **0.65** | 0.19 |

- 随机采样生成的数字大多清晰可辨，少数偏模糊——这是 VAE 的典型特征。
- 重建图与原图形状高度一致。
- 潜在空间插值（如 5 → 0）平滑连续，说明潜在空间具有连续性。

效果图见 `outputs/generated.png`、`outputs/reconstructions.png`、`outputs/interpolation.png`。

### CIFAR-10 彩色图（CPU，10 轮，约 28 分钟）

| Epoch | 总损失 | 重建损失 | KL |
|---|---|---|---|
| 01 | 14.95 | 14.74 | 0.21 |
| 03 | 14.38 | 14.11 | 0.28 |
| 05 | 14.34 | 14.05 | 0.29 |
| 08 | 14.31 | 14.02 | 0.29 |
| 10 | **14.30** | **14.01** | 0.29 |

- 损失为每张图所有像素（3×32×32）的 BCE 之和，因此数值看起来比 MNIST 大很多。
- 参数量 425,731，训练 10 轮共 1699 秒。
- 生成图呈现出颜色和大致场景（天空、草地、动物色块等），但整体偏模糊、轮廓不清。这是简单 VAE 在 32×32 彩色图上的典型表现——32 维潜在空间 + 像素级 BCE 损失难以保留高频细节。
- 重建图同样偏模糊；潜在空间插值平滑，颜色逐渐过渡。

效果图见 `outputs_cifar/generated.png`、`outputs_cifar/reconstructions.png`、`outputs_cifar/interpolation.png`。

加载 CIFAR-10 模型：

```python
import torch
from train_vae_cifar import VAE

ckpt = torch.load("outputs_cifar/vae_cifar.pth", weights_only=True)
model = VAE(latent_dim=ckpt["latent_dim"])
model.load_state_dict(ckpt["model_state"])
model.eval()

with torch.no_grad():
    imgs = model.decode(torch.randn(64, ckpt["latent_dim"]))  # [64, 3, 32, 32]
```

## 原理简述

- **编码器**把图片压缩成潜在分布 `q(z|x) = N(mu, sigma^2)`；
- **KL 散度**约束该分布接近标准正态 `N(0, I)`，让潜在空间规整、可随机采样；
- **重参数化技巧**把采样写成 `z = mu + sigma * eps`，使梯度可反向传播；
- **解码器**从 `z` 还原图片；随机 `z ~ N(0, I)` 解码即得到新图。

## 后续可以尝试

- 增大 `--latent-dim`（如 32~64）、增加训练轮数
- 在 CIFAR-10 上改用 MSE 重建损失、调节 KL 权重 `beta`（β-VAE）
- 过渡到 GAN、DDPM 扩散模型，或对 Stable Diffusion 做 LoRA 微调来生成照片级图像

## License

MIT
