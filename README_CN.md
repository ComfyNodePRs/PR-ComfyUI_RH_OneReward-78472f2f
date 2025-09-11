# ComfyUI OneReward 节点

一个用于ComfyUI的自定义节点，集成OneReward模型，实现高质量的图像填充、修复和擦除功能。

## ✨ 特性

- 🎨 **智能图像填充**: 基于FLUX架构的OneReward模型
- 🖼️ **图像修复**: 根据提示词智能填充图像空白区域
- 🧽 **图像擦除**: 自动移除图像中不需要的元素
- 🔄 **CFG支持**: 内置分类器自由引导，提升生成质量
- ⚙️ **内存优化**: 支持量化和CPU卸载，适用于消费级GPU（约16GB显存）
- 🚀 **灵活控制**: 支持真CFG参数调节，精细控制生成结果

## 🔧 节点列表

### 核心节点
- **RH_OneReward_Loader**: 加载和初始化OneReward模型，包含优化选项
- **RH_OneReward_Sampler**: 带提示词的图像填充和修复生成器
- **RH_OneReward_Eraser**: 智能图像元素擦除器

## 🚀 快速安装

### 步骤1: 安装节点
```bash
# 进入ComfyUI自定义节点目录
cd ComfyUI/custom_nodes

# 克隆仓库
git clone https://github.com/HM-RunningHub/ComfyUI_RH_OneReward

# 安装依赖
cd ComfyUI_RH_OneReward
pip install -r requirements.txt
```

### 步骤2: 下载所需模型
```bash
# 下载FLUX.1-Fill-dev模型（必需的基础模型）
huggingface-cli download black-forest-labs/FLUX.1-Fill-dev --local-dir models/black-forest-labs/FLUX.1-Fill-dev

# 下载OneReward模型
# 下载标准OneReward模型
huggingface-cli download black-forest-labs/flux.1-fill-dev-OneReward-transformer --local-dir models/OneReward/flux.1-fill-dev-OneReward-transformer

# 下载动态OneReward模型（可选）
huggingface-cli download black-forest-labs/flux.1-fill-dev-OneRewardDynamic-transformer --local-dir models/OneReward/flux.1-fill-dev-OneRewardDynamic-transformer

# 最终模型结构应该如下：
models/
├── black-forest-labs/
│   └── FLUX.1-Fill-dev/
│       ├── text_encoder/
│       ├── text_encoder_2/
│       ├── tokenizer/
│       ├── tokenizer_2/
│       ├── transformer/
│       ├── vae/
│       └── scheduler/
└── OneReward/
    ├── flux.1-fill-dev-OneReward-transformer/
    └── flux.1-fill-dev-OneRewardDynamic-transformer/
    
# 重启ComfyUI
```

## 📖 使用方法

### 基础工作流
```
[RH_OneReward_Loader] → [RH_OneReward_Sampler] → [Save Image]
```

### 生成类型

#### 图像填充
- 加载需要填充的图像
- 提供遮罩图层，标记需要填充的区域
- 输入描述填充内容的文本提示
- 生成智能填充的图像

#### 图像修复
- 加载有缺陷或不完整的图像
- 使用遮罩标记需要修复的区域
- 输入修复内容的描述提示
- 生成自然修复的图像

#### 图像擦除
- 使用 RH_OneReward_Eraser 节点
- 加载包含不需要元素的图像
- 提供遮罩标记需要移除的区域
- 自动移除并填充背景

## 🛠️ 技术要求

- **GPU**: 16GB+显存（支持量化优化）
- **内存**: 推荐32GB+
- **存储**: 约30GB用于所有模型
  - FLUX.1-Fill-dev: ~24GB
  - OneReward模型: ~6GB
- **CUDA**: 优化性能需要CUDA支持

## ⚠️ 重要提示

- **模型路径**: 模型必须放置在特定目录：
  - FLUX.1-Fill-dev → `models/black-forest-labs/FLUX.1-Fill-dev/`
  - OneReward模型 → `models/OneReward/`
- 低内存GPU会自动启用量化和CPU卸载优化
- 所有模型文件必须在首次使用前下载完成
- 支持true_cfg参数调节生成质量

## 📄 许可证

本项目采用Apache 2.0许可证。

## 🔗 参考链接

- [OneReward项目页面](https://github.com/bytedance/OneReward)
- [FLUX.1-Fill模型](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
- [OneReward HuggingFace](https://huggingface.co/black-forest-labs/flux.1-fill-dev-OneReward-transformer)
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI)

## 🤝 贡献

欢迎贡献！请随时提交问题和拉取请求。

## ⭐ 引用

如果您觉得这个项目有用，请考虑引用相关论文：

```bibtex
@article{onereward2024,
    title={OneReward: Unified Image Inpainting and Outpainting},
    author={OneReward Team},
    year={2024},
    journal={arXiv preprint},
}
```
