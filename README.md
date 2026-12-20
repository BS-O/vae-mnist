# VAE 图像生成入门：从 MNIST 到 CIFAR-10

用 PyTorch 实现 **VAE（Variational Autoencoder，变分自编码器）**，在 MNIST 手写数字（灰度）和 CIFAR-10（彩色）上训练并生成新图像；并包含一个针对彩色图的增强版（更大的潜在空间、额外卷积、MSE 重建损失、余弦学习率）。

## 项目结构

```
vae-mnist/
├── train_vae.py            # 基础版：MNIST 灰度图 VAE（28x28）
├── train_vae_cifar.py      # 基础版：CIFAR-10 彩色图 VAE（32x32）
├── train_vae_cifar_v2.py   # 增强版：CIFAR-10 彩色图 VAE（20 轮）
├── train_vae_cifar_v3.py  # 128x128 版：CIFAR-10 上采样到 128x128，12 轮
├── export_onnx.py          # 把增强版解码器导出为 ONNX（供便携版使用）
├── export_onnx_v3.py       # 把 128x128 v3 解码器导出为 ONNX
├── portable/               # 便携版推理程序
│   ├── app_vae.py          # Tkinter 图形界面 + 无头自检模式（32x32，v2）
│   ├── app_vae_128.py      # Tkinter 图形界面 + 无头自检模式（128x128，v3）
│   ├── vae_decoder.onnx    # 导出的解码器（约 0.91 MB）
│   ├── vae_decoder_128.onnx# 128x128 v3 解码器（约 1.89 MB）
│   ├── dist/               # 构建产物：VAE_CIFAR_Portable.exe（不提交，见 Releases）
│   └── dist128/            # 构建产物：VAE_CIFAR128_Portable.exe（不提交，见 Releases）
├── outputs/                # MNIST 训练结果与模型
│   ├── generated.png       # 随机采样生成的 64 张数字图
│   ├── reconstructions.png # 上排原图 / 下排重建图
│   ├── interpolation.png   # 潜在空间插值（数字渐变）
│   ├── samples_epoch01.png ... samples_epoch10.png
│   └── vae.pth             # 训练好的权重
├── outputs_cifar/          # CIFAR-10 基础版结果与模型（10 轮）
│   ├── generated.png
│   ├── reconstructions.png
│   ├── interpolation.png
│   ├── samples_epoch01.png ... samples_epoch10.png
│   └── vae_cifar.pth
├── outputs_cifar_v2/       # CIFAR-10 增强版结果与模型（20 轮）
│   ├── generated.png
│   ├── reconstructions.png
│   ├── interpolation.png
│   ├── samples_epoch01.png ... samples_epoch20.png
│   └── vae_cifar_v2.pth
├── outputs_cifar_v3/       # CIFAR-10 128x128 版结果与模型（12 轮，每个轮抽 25000 张）
├── .gitignore
├── LICENSE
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

### 2. 训练 CIFAR-10 彩色 VAE（基础版）

```bash
python train_vae_cifar.py --epochs 10
```

常用参数：`--epochs`、`--latent-dim`（默认 32）、`--batch-size`、`--lr`、`--out-dir`（默认 `./outputs_cifar`）。

### 3. 训练 CIFAR-10 彩色 VAE（增强版）

```bash
python train_vae_cifar_v2.py --epochs 20
```

常用参数：`--epochs`（默认 20）、`--latent-dim`（默认 128）、`--batch-size`、`--lr`、`--out-dir`（默认 `./outputs_cifar_v2`）。

### 4. 训练 CIFAR-10 128x128 VAE v3

```bash
python train_vae_cifar_v3.py --epochs 12
```

常用参数：`--epochs`（默认 12）、`--samples-per-epoch`（默认 25000，每个轮随机抽取该数量的训练图）、`--batch-size`、`--lr`、`--out-dir`（默认 `./outputs_cifar_v3`）。

说明：CIFAR-10 原图是 32x32，这里在数据加载时用双线性插值放大到 128x128 作为训练目标；网络为 4 次 stride-2 下采样/上采样、约 137 万参数，用 channels_last 内存格式在 2 核 CPU 上可行。

### 5. 加载已训练模型生成新图

```python
import torch
from torchvision.utils import save_image
from train_vae import VAE

ckpt = torch.load("outputs/vae.pth", weights_only=True)
model = VAE(latent_dim=ckpt["latent_dim"])
model.load_state_dict(ckpt["model_state"])
model.eval()

with torch.no_grad():
    z = torch.randn(64, ckpt["latent_dim"])
    imgs = model.decode(z)          # [64, 1, 28, 28]，取值 [0, 1]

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

### CIFAR-10 基础版（`train_vae_cifar.py`）

- 输入：`3 x 32 x 32` RGB 图
- 编码器：3 层 stride-2 卷积（带 BatchNorm）→ `Linear(1024→256)` → `mu / logvar`（维度 32）
- 解码器：`Linear(32→64*4*4)` → 3 层转置卷积（带 BatchNorm）→ `Sigmoid`
- 训练时使用随机水平翻转做数据增强
- 损失：`BCE（sum） + KL`，参数量 425,731

### CIFAR-10 增强版（`train_vae_cifar_v2.py`）

- 潜在维度 32 → **128**
- 编码器/解码器在 `4x4` 瓶颈处各增加一层 `3x3` 卷积，参数量 425,731 → **647,491**
- 重建损失 BCE → **MSE（sum）**，输出层仍为 `Sigmoid`
- 优化器：Adam（lr=1e-3），**余弦退火**到 1e-4
- 训练 20 轮，随机水平翻转

### CIFAR-10 128x128 版 v3（`train_vae_cifar_v3.py`）

- 输入：`3 x 128 x 128` RGB 图（CIFAR-10 原图 32x32 在加载时双线性放大）
- 编码器：4 次 stride-2 卷积（宽度 16→24→32→48，带 BatchNorm）→ `Linear(8*8*48 → 256)` → `mu` / `logvar`（维度 128）
- 解码器：latent 128 → 4 次转置卷积（反向上采样回 128x128）→ `Sigmoid`
- 损失：MSE（sum）+ KL，输出层仍为 `Sigmoid`；优化器 Adam（lr=1e-3），余弦退火到 1e-4
- 参数量：1,368,099；每个轮抽 25000 张图训练

## 训练结果

> 说明：早期版本的脚本在统计损失时多除了一次 batch size，显示的数值是真实值（每张图损失之和）的 1/128。脚本已修正；下表中的历史结果换算为真实值（约数），增强版的数值是修正后脚本直接输出的。

### MNIST（CPU，10 轮，约 21 分钟）

| Epoch | 总损失 | 重建损失 | KL |
|---|---|---|---|
| 01 | ≈204.8 | ≈189.4 | ≈14.1 |
| 03 | ≈119.0 | ≈96.0 | ≈23.0 |
| 05 | ≈111.4 | ≈88.3 | ≈23.0 |
| 08 | ≈108.8 | ≈84.5 | ≈24.3 |
| 10 | ≈107.5 | ≈83.2 | ≈24.3 |

- 随机采样生成的数字大多清晰可辨，少数偏模糊——这是 VAE 的典型特征。
- 重建图与原图形状高度一致。
- 潜在空间插值（如 5 → 0）平滑连续，说明潜在空间是连续的。

效果图见 `outputs/generated.png`、`outputs/reconstructions.png`、`outputs/interpolation.png`。

### CIFAR-10 彩色图 · 基础版（CPU，10 轮，约 28 分钟）

| Epoch | 总损失 | 重建损失（BCE） | KL |
|---|---|---|---|
| 01 | ≈1913.6 | ≈1886.7 | ≈26.9 |
| 03 | ≈1840.6 | ≈1806.1 | ≈35.8 |
| 05 | ≈1835.5 | ≈1798.4 | ≈37.1 |
| 08 | ≈1831.7 | ≈1794.6 | ≈37.1 |
| 10 | ≈1830.4 | ≈1793.3 | ≈37.1 |

- 生成图呈现出颜色和大致场景色块，但整体偏模糊、轮廓不清；32 维潜在空间 + 像素级 BCE 难以保留高频细节。

效果图见 `outputs_cifar/generated.png`、`outputs_cifar/reconstructions.png`、`outputs_cifar/interpolation.png`。

加载基础版模型：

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

### CIFAR-10 彩色图 · 增强版 v2（CPU，20 轮，约 53 分钟）

| Epoch | 总损失 | 重建损失（MSE） | KL |
|---|---|---|---|
| 01 | 130.11 | 120.73 | 9.38 |
| 03 | 90.63 | 76.49 | 14.13 |
| 05 | 85.13 | 70.82 | 14.31 |
| 10 | 82.70 | 68.13 | 14.57 |
| 15 | 81.16 | 66.35 | 14.81 |
| 20 | **80.69** | **65.83** | 14.85 |

- 重建损失是每张图所有像素（3×32×32）的 **MSE 之和**，与基础版的 BCE 不可直接比较；KL 约为 14.85 nats/图（潜在维度 128）。
- MSE 最终约 65.8/图，折合每像素约 0.0214（RMSE ≈ 0.146）。
- 与基础版相比：色彩更丰富鲜明，大块结构（天空、草地、动物色块）的还原更准确，重建图的颜色与原图更接近；潜在空间插值过渡更平滑。
- 但生成图依然整体模糊、缺少细节——在 32×32 分辨率、单张 CPU 训练的小型 VAE 上，这属于预期结果。要获得照片级清晰度需要 GAN / 扩散模型等更强的生成模型。
- 调试记录：曾尝试把 MSE 缩放后再加 KL，结果 KL 项相对过强导致**后验坍塌**（解码器忽略潜在变量，只输出灰色色块）；恢复 MSE 量级后训练正常。

效果图见 `outputs_cifar_v2/generated.png`、`outputs_cifar_v2/reconstructions.png`、`outputs_cifar_v2/interpolation.png`。

加载增强版模型：

```python
import torch
from torchvision.utils import save_image
from train_vae_cifar_v2 import VAE

ckpt = torch.load("outputs_cifar_v2/vae_cifar_v2.pth", weights_only=True)
model = VAE(latent_dim=ckpt["latent_dim"])
model.load_state_dict(ckpt["model_state"])
model.eval()

with torch.no_grad():
    imgs = model.decode(torch.randn(64, ckpt["latent_dim"]))  # [64, 3, 32, 32]
save_image(imgs, "my_cifar_samples.png", nrow=8)
```

### CIFAR-10 128x128 版 v3（CPU，12 轮，约 4.2 小时）

| 总损失 | 重建损失 | KL |
|---|---|---|
| **523.52** | **406.08** | **117.43** |

- 每个轮训练 25000 张图（共约 6 轮的完整数据量）；单轮耗时波动较大（9–32 分钟，因与其它任务抢 CPU），总耗时约 4.2 小时。
- 生成图尺寸为 128x128，但内容仍主要来自 32x32 原图的放大，整体仍偏模糊——这是数据来源决定的，并非模型结构问题。

效果图见 `outputs_cifar_v3/generated.png`、`outputs_cifar_v3/reconstructions.png`、`outputs_cifar_v3/interpolation.png`。

加载 v3 模型：

```python
import torch
from train_vae_cifar_v3 import VAE128

ckpt = torch.load("outputs_cifar_v3/vae_cifar_v3.pth", weights_only=True)
model = VAE128(latent_dim=ckpt["latent_dim"])
model.load_state_dict(ckpt["model_state"])
model.eval()

with torch.no_grad():
    imgs = model.decode(torch.randn(64, ckpt["latent_dim"]))  # [64, 3, 128, 128]
```

## 便携版：ONNX 单文件 exe（无需 Python / PyTorch）

增强版训练好后，只把**解码器**导出为 ONNX，并用 [onnxruntime](https://onnxruntime.ai/) 推理，即可脱离 PyTorch 打包成很小的 Windows 单文件程序。

| 项目 | 数值 |
|---|---|
| 模型文件 `portable/vae_decoder.onnx` | 0.91 MB |
| 单文件 exe `portable/dist/VAE_CIFAR_Portable.exe` | **46.3 MB** |
| 运行依赖 | 仅 Windows x64，无需安装 Python |
| 导出校验 | 与 PyTorch 输出最大绝对误差 ≈ 1.3e-7 |
| 64 张图生成耗时 | 约 0.5 秒（CPU） |
| exe 自检耗时 | 约 9.7 秒（含单文件解压、启动和生成 64 张图） |

### 构建步骤

```bash
# 1. 导出解码器为 ONNX（需要 onnx）
pip install onnx
python export_onnx.py

# 2. 建立干净的打包环境（避免把本机其它大包打进去）
python -m venv portable/buildenv
portable/buildenv/Scripts/python -m pip install numpy pillow onnxruntime pyinstaller

# 3. 打包单文件 exe
portable/buildenv/Scripts/python -m PyInstaller --noconfirm --clean --onefile --windowed ^
  --name VAE_CIFAR_Portable ^
  --distpath portable/dist --workpath portable/build --specpath portable ^
  --add-data "portable/vae_decoder.onnx;." portable/app_vae.py
```

> 注意：直接用系统全局 Python 打包会把环境里的 torch/transformers 等一并分析进去，exe 膨胀到 289 MB 且可能启动失败；务必使用干净的虚拟环境或显式 `--exclude-module`。

### 使用

- **图形界面**：双击 `VAE_CIFAR_Portable.exe`，输入种子（留空则随机），点击“生成”，可保存高清 PNG（8×8 网格，共 64 张彩色图）。
- **无头自检**：
  ```bash
  VAE_CIFAR_Portable.exe --selftest out.png --seed 42
  ```
- 源代码方式运行：`python portable/app_vae.py`（需要 numpy、pillow、onnxruntime）。

### 128x128 v3 便携版

v3（`train_vae_cifar_v3.py`）的解码器同样导出为 ONNX，并打包出一个 128x128 输出的单文件 exe。

| 项目 | 数值 |
|---|---|
| 模型文件 `portable/vae_decoder_128.onnx` | 1.89 MB |
| 单文件 exe `portable/dist128/VAE_CIFAR128_Portable.exe` | **47.1 MB** |
| 运行依赖 | 仅 Windows x64，无需安装 Python |
| 导出校验 | 与 PyTorch 输出最大绝对误差 ≈ 2.4e-7 |
| 64 张图生成耗时 | 约 0.6 秒（CPU） |
| exe 自检耗时 | 约 13.5 秒（含单文件解压、启动和生成 64 张图） |

构建步骤：

```bash
# 导出 v3 解码器
pip install onnx
python export_onnx_v3.py

# 打包 128x128 版本（需要 app_vae_128.py + vae_decoder_128.onnx）
portable\buildenv\Scripts\python.exe -m PyInstaller --noconfirm --clean --onefile --windowed ^
  --name VAE_CIFAR128_Portable ^
  --distpath portable\dist128 --workpath portable\build128 --specpath portable ^
  --add-data "portable\vae_decoder_128.onnx;." portable\app_vae_128.py
```

使用：双击 `VAE_CIFAR128_Portable.exe` 打开 GUI；无头自检：

```bash
VAE_CIFAR128_Portable.exe --selftest out.png --seed 42
```

## 原理简述

- **编码器**把图片压缩成潜在分布 `q(z|x) = N(mu, sigma^2)`；
- **KL 散度**约束该分布接近标准正态 `N(0, I)`，让潜在空间规整、可随机采样；
- **重参数化技巧**把采样写成 `z = mu + sigma * eps`，使梯度可反向传播；
- **解码器**从 `z` 还原图片；随机 `z ~ N(0, I)` 解码即得到新图。

## 后续可以尝试

- 继续增大模型宽度/深度、在 CIFAR-10 上训练更多轮或尝试 β-VAE、free bits、KL warmup
- 改用感知损失 / LPIPS、加入残差块与注意力
- 过渡到 GAN、DDPM 扩散模型，或对 Stable Diffusion 做 LoRA 微调来生成照片级图像

## License

MIT
