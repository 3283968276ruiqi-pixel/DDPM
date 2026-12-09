# DDPM & DDIM: Image Generation on MNIST

基于 **PyTorch** 实现 DDPM（Denoising Diffusion Probabilistic Models）和 DDIM（Denoising Diffusion Implicit Models），在 MNIST 手写数字数据集上完成扩散模型训练、图像生成与采样性能对比。

本项目主要用于学习扩散模型的基本原理、U-Net 噪声预测网络，以及 DDIM 加速采样方法。

## 1. Project Overview

扩散模型通过逐步向数据添加高斯噪声，再学习反向去噪过程，从随机噪声中生成新的图像。

本项目主要完成以下内容：

- 实现 DDPM 前向扩散过程与反向去噪采样。
- 基于 PyTorch 搭建 U-Net 噪声预测网络。
- 使用 MNIST 数据集训练扩散模型。
- 实现 DDIM 确定性采样（η = 0）。
- 对比不同采样步数下的图像生成效果与推理速度。

## 2. Model Architecture

### 2.1 DDPM

DDPM 通过逐步向原始图像添加高斯噪声，使图像最终接近标准正态分布。

前向扩散过程可以表示为：

\[
q(x_t|x_{t-1})=\mathcal{N}
(x_t;\sqrt{1-\beta_t}x_{t-1},\beta_t I)
\]

利用累积噪声系数，可以直接从原始图像得到任意时间步的加噪结果：

\[
x_t=\sqrt{\bar{\alpha}_t}x_0+
\sqrt{1-\bar{\alpha}_t}\epsilon
\]

其中：

- \(x_0\)：原始图像。
- \(x_t\)：第 \(t\) 个时间步的加噪图像。
- \(\beta_t\)：噪声调度参数。
- \(\bar{\alpha}_t\)：累积信号保留系数。
- \(\epsilon\)：标准高斯噪声。

训练过程中，U-Net 接收加噪图像和时间步信息，预测添加的噪声，并通过噪声预测损失进行优化。

### 2.2 U-Net

本项目使用 U-Net 作为噪声预测网络，主要包含：

- **Time Embedding**：将时间步编码为向量，为网络提供当前扩散阶段的信息。
- **Downsampling**：逐步降低特征图空间分辨率，提取更深层的特征。
- **Middle Block**：处理高层语义特征。
- **Upsampling**：逐步恢复特征图空间分辨率。
- **Skip Connections**：连接编码器和解码器对应层，保留空间信息。
- **Output Layer**：输出预测噪声。

### 2.3 DDIM

DDIM 在 DDPM 的基础上提供了另一种采样方式。

与 DDPM 逐步执行 1000 次反向去噪不同，DDIM 可以选择较少的时间步进行采样，从而减少模型前向计算次数。

本项目实现了确定性 DDIM 采样（η = 0），并测试了 50、200 和 1000 步的采样效果。

## 3. Experiments

### 3.1 Dataset and Training

| 配置 | 参数 |
|---|---|
| Dataset | MNIST |
| Image Size | 28 × 28 |
| Channels | 1 |
| Batch Size | 128 |
| Diffusion Steps | 1000 |
| Beta Start | 0.0001 |
| Beta End | 0.02 |
| Model | U-Net |
| Framework | PyTorch |
| Training Epochs | 50 |

### 3.2 Sampling Speed Comparison

在相同初始噪声条件下，对 DDPM 和不同采样步数的 DDIM 进行推理速度测试。

每次生成 16 张图像，经过预热后重复测量 3 次并取平均值。

| Sampling Method | Steps | Time (s) | Speedup |
|---|---:|---:|---:|
| DDPM | 1000 | 4.2862 | 1.00× |
| DDIM | 1000 | 4.1177 | 1.04× |
| DDIM | 200 | 0.8092 | 5.30× |
| DDIM | 50 | 0.2081 | 20.60× |

实验结果表明：

- DDIM 在相同采样步数下与 DDPM 的推理耗时接近。
- 减少 DDIM 的采样步数可以显著降低推理时间。
- DDIM 50 步采样相较于 DDPM 1000 步采样，在本次实验中实现约 20.60 倍的速度提升。

需要注意，速度提升与实验硬件、批量大小、模型结构和具体实现有关，不能直接视为普遍性能结论。

### 3.3 Visualization

不同采样方法的生成效果对比：

![DDPM and DDIM Comparison](results/ddpm_ddim_comparison.png)

## 4. Project Structure

```text
DDPM/
│
├── checkpoints/
│   └── ddpm_mnist_unet.pth
│
├── data/
│   └── MNIST/
│       └── raw/
│
├── models/
│   └── models.py
│
├── notebooks/
│   ├── 01_data_and_forward_diffusion.ipynb
│   └── 02_reverse_diffusion.ipynb
│
├── results/
│   └── ddpm_ddim_comparison.png
│
├── .gitignore
└── README.md
```

## 5. How to Run

### Environment

建议使用 Python 和 PyTorch 环境，并安装以下依赖：

```bash
pip install torch torchvision matplotlib numpy
```

### Run Notebooks

按照以下顺序运行：

1. `01_data_and_forward_diffusion.ipynb`
   - 加载 MNIST 数据集。
   - 理解并实现前向扩散过程。
   - 可视化不同时间步下的加噪图像。

2. `02_reverse_diffusion.ipynb`
   - 构建并加载 U-Net 模型。
   - 训练或加载训练好的模型。
   - 实现 DDPM 反向采样。
   - 实现 DDIM 采样。
   - 比较不同采样步数下的生成效果和推理速度。

训练好的模型权重位于：

```text
checkpoints/ddpm_mnist_unet.pth
```

## 6. Key Takeaways

通过本项目，主要学习和实践了：

- 扩散模型的前向加噪与反向去噪机制。
- 基于 PyTorch 实现 U-Net 噪声预测网络。
- 时间步嵌入在扩散模型中的作用。
- DDPM 与 DDIM 的采样机制及其区别。
- 通过控制采样步数优化生成模型的推理效率。
- 使用对照实验分析生成效果与推理性能。



**Author:** ruiqi

**Framework:** PyTorch

**Task:** Generative Models / Diffusion Models
