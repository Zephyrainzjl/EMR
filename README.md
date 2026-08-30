# EMR


<p align="center">
  <img src="./assets/cover.jpg" alt="EMR cover" width="100%" />
</p>


基于 PyTorch 的三维微观结构重构与生成项目。EMR 从二维或三维参考图像中采样切片，使用二维判别器约束三维生成器，以生成多相、灰度或彩色三维体数据，并支持 TIFF 导出、切片转换和后处理降噪。

> 当前项目以研究代码形式提供，训练成本和显存占用取决于图像尺寸、批量大小与网络通道数。正式训练前建议先使用较小参数验证数据和配置。

## 功能特性

- 从 PNG、JPG、二维 TIFF 或三维 TIFF 创建训练切片
- 使用 WGAN-GP 训练二维判别器与三维生成器
- 支持各向同性数据，以及三个方向的各向异性参考图像
- 提供卷积、Pixel Shuffle、SE Layer 和注意力等模型实现
- 将生成结果保存为三维 TIFF
- 将三维 TIFF 拆分为连续编号的二维切片
- 提供区域清理、体素平滑与图像降噪工具

## 项目结构

```text
EMR/
├── Trainer_conv.py       # 卷积生成器训练入口
├── Trainer_pix.py        # Pixel Shuffle 模型训练入口
├── Trainer_SElayer.py    # SE Layer 模型训练入口
├── Trainer_diff.py       # 实验性模型训练入口
├── model_*.py            # 生成器与判别器结构
├── TensorDataset.py      # 图像读取、随机裁剪与张量数据集构建
├── generate.py           # 体数据生成、切片与后处理工具
├── denoise.py            # 二维图像降噪与区域清理
├── transfer2tif.py       # 三维 TIFF 转二维切片
├── load_config.py        # YAML 配置读取
├── helper.py             # 训练、可视化与模型保存辅助函数
└── notebooks/            # 实验 Notebook 与调用示例
```

## 环境要求

- Python 3.10 或更高版本
- PyTorch
- 推荐使用支持 CUDA 的 NVIDIA GPU

安装项目当前代码所需的主要依赖：

```bash
python -m pip install torch numpy matplotlib pyyaml tifffile scipy opencv-python scikit-image scikit-learn
```

PyTorch 的 CUDA 版本应与你的显卡驱动和 CUDA 环境匹配，建议按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)选择安装命令。

## 快速开始

### 1. 准备数据

支持的数据类型包括：

| `data_type` | 输入数据 |
| --- | --- |
| `png` / `jpg` | 二维离散相图像 |
| `tif2D` | 二维 TIFF 图像 |
| `tif3D` | 三维 TIFF 体数据 |
| `colour` | RGB 彩色图像 |
| `grayscale` | 灰度图像 |

`data_path` 应为路径列表。只提供一张图像时，训练器会将其用于三个方向（各向同性）；提供三张图像时，依次作为三个正交方向的参考数据（各向异性）。参考图像的尺寸必须大于 `image_size`。

### 2. 创建配置文件

在项目外层或你自己的 `configs/` 目录中创建 YAML 文件，例如 `configs/example.yaml`：

```yaml
output_path:
  # 文件名前缀；父目录需提前创建
  out_pth: "outputs/emr_demo"

data:
  data_path:
    - "data/reference.png"
  data_type: "png"
  image_type: "nphase"
  image_size: 64
  img_channels: 2
  scale: 1

model_params:
  z_channels: 32
  d_kernel: [4, 4, 4, 4]
  d_stride: [2, 2, 2, 2]
  d_feature_channels: [2, 64, 128, 256, 1]
  d_padding: [1, 1, 1, 1]
  g_scale: [2, 2, 2, 2]
  g_feature_channels: [32, 256, 128, 64, 2]

training_params:
  num_gpu: 1
  num_epochs: 100
  batch_size: 32
  Discriminator_batch_size: 1
  lr_Generator: 0.0001
  lr_Discriminator: 0.0001
  beta1: 0.5
  beta2: 0.9
  Lambda: 10
  critic_iters: 5
  cudnn_benchmark: true
  workers: 0
  lz: 4

generation:
  lf: 4
  periodic: false
```

配置时请保持以下关系：

- `d_feature_channels[0] == img_channels`
- `g_feature_channels[0] == z_channels`
- `g_feature_channels[-1] == img_channels`
- 生成尺寸由潜变量边长 `lz` 和 `g_scale` 共同决定；上述示例为 `4 × 2 × 2 × 2 × 2 = 64`
- 对离散多相图像，`img_channels` 应与参考图像中的相数量一致

### 3. 开始训练

由于源码使用包内相对导入，请从 `EMR` 的父目录运行：

```bash
python -c "from EMR.Trainer_conv import Trainer; Trainer('EMR/configs/example.yaml')"
```

也可以在 Python 脚本中调用：

```python
from EMR.Trainer_conv import Trainer

Trainer("EMR/configs/example.yaml")
```

训练过程中会定期保存生成器、判别器、训练切片和损失曲线。文件名均以 `output_path.out_pth` 为前缀。

### 4. 生成三维结构

训练完成并保留对应的 `*_Gen.pt` 与 `*_params.data` 文件后运行：

```python
from EMR.generate import generator

generator("EMR/configs/example.yaml")
```

生成结果将以 TIFF 格式写入配置的输出前缀。当前生成辅助函数会直接使用 CUDA，因此执行生成时需要可用的 CUDA 环境。

## TIFF 切片转换

将三维 TIFF 沿第一个维度拆分为二维图像：

```python
from EMR.transfer2tif import save_3d_tif_to_2d_slices

save_3d_tif_to_2d_slices(
    input_tif_path="outputs/emr_demo.tif",
    output_folder="outputs/emr_demo_slices",
    slice_prefix="slice",
)
```

输出文件将按 `slice_00.tif`、`slice_01.tif` 等形式连续编号。

## 模型选择

不同训练入口对应不同的生成器实现，但使用相同的主要配置结构：

| 训练入口 | 模型文件 | 说明 |
| --- | --- | --- |
| `Trainer_conv.py` | `model_conv.py` | 卷积、三维 Pixel Shuffle 与 SE 模块组合，推荐作为默认入口 |
| `Trainer_pix.py` | `model_pix.py` | Pixel Shuffle 生成器变体 |
| `Trainer_SElayer.py` | `model_SElayer.py` | 强化通道注意力的生成器变体 |
| `Trainer_diff.py` | `model_attention.py` | 实验性注意力/细化训练流程 |

## 注意事项

- 配置中的输出父目录不会由主训练入口自动创建，请提前建立。
- 当前数据集构建会一次性在内存中生成大量随机切片；处理高分辨率数据时请留意内存占用。
- Windows 下使用多进程数据加载可能需要将入口放在 `if __name__ == "__main__":` 中；如遇问题可先设置 `workers: 0`。
- `Trainer_diff.py` 依赖实验性扩散模块；使用前请确认相关模块已加入当前环境。
- 若输入是标签图或多相图，请避免有损压缩，以免产生额外相值。

## 许可证

本项目采用 [MIT License](./LICENSE) 开源。

