# Image Translate - 图片文字识别翻译重绘工具

图片内英文文字识别、翻译、中文重绘的一站式工具。基于 PaddleOCR 进行文字识别与文档布局分析，通过 LLM API 进行段落级翻译，自动将原文区域替换为中文译文。

## 动念

本项目是为弥补作者尝试进行英文PDF转中文PDF过程中缺失的一环。  

1. 通过MinerU Gradio将英文PDF转为MD+images。
2. z.ai将英文MD转为中文MD。
3. 没有找到趁手的工具将包含大量英文文字的images图片转为包含中文翻译的图片。（The missing piece of the puzzle）
4. MD转PDF。满街都是：VSCode插件，打印到pdf，typora等。

## 思路

1. 先是考虑用PaddleOCR按行提取英文文字及坐标，然后原地用背景色和前景色，原字体大小将翻译后的文字绘制替换。
2. 后考虑单行文字有折行情况，翻译准确率不如整段落方式，因此添加了布局识别找到段落后进行翻译的方式。
3. 2种方式各有所长，严重依赖原图中英文呈现方式：文章截图型，文字表格型，流程图型等，因此将2种方式都予以保留。

## 效果

基本满意，远不完美。还有很多优化空间，如段落方式时根据聚合的段落坐标计算中文字体大小，折行宽度等。表格类内容，每一列劲量保持相同字体大小和行宽等。

## 核心特性

- **PPStructureV3 文档布局识别**：自动检测段落、标题等结构，实现段落级翻译，保留上下文语义连贯性
- **段落级翻译**：整段文字一起翻译，避免行级翻译造成的语义割裂
- **段落级绘制**：整段区域统一填充背景色和绘制译文，视觉效果更自然
- **启发式段落聚合**：作为 fallback，当布局识别不可用时按空间关系聚合行
- **目录级批处理**：传入目录自动遍历所有图片（含子目录），保持目录结构
- **颜色自适应**：自动分析原文区域的文字颜色和背景颜色，译文保持一致的视觉风格
- **Unicode 路径兼容**：支持中文路径（Windows 兼容）

## 环境要求

- Python >= 3.10
- 系统需安装中文字体（Noto Sans SC / 文泉驿 / LXGW WenKai 等）

## 快速开始

### 1. 安装 uv

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. 初始化项目

```bash
# 克隆项目后进入目录
cd image-translate

# 使用 uv 同步依赖（自动创建虚拟环境并安装所有依赖）
uv sync
```

> **注意**：PaddlePaddle 3.0.0 在部分平台上可能需要从官方源安装。如果 `uv sync` 时 PaddlePaddle 安装失败，请参考下方"常见问题"章节。

### 3. 配置环境变量

复制样例配置文件并填写你的 LLM API 信息：

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入有效的 API Key 和 Base URL：

```dotenv
LLM_API_KEY=sk-your-api-key-here
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o
```

### 4. 运行

```bash
# 使用 uv 运行
uv run python image-translate.py ./images

# 或者激活虚拟环境后直接运行
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows
python image-translate.py ./images
```

## 使用方式

```bash
# 原址备份(org_前缀)后替换
python image-translate.py <输入目录>

# 输出到另一目录，保留子目录结构
python image-translate.py <输入目录> -o <输出目录>

# 等同于原址备份替换
python image-translate.py <输入目录> -o <同目录>

# 启发式段落聚合模式（不使用 PPStructureV3）
python image-translate.py --mode paragraph <输入目录>

# 原始行级翻译模式
python image-translate.py --mode line <输入目录>
```

### 参数说明

| 参数 | 缩写 | 默认值 | 说明 |
|------|------|--------|------|
| `input_dir` | - | 必填 | 输入目录路径，递归处理目录下所有图片 |
| `--mode` | `-m` | `structure` | 翻译模式: `structure`(布局识别), `paragraph`(段落聚合), `line`(行级翻译) |
| `--output` | `-o` | 无 | 输出目录路径。不指定则在原目录备份(org_前缀)后替换 |

### 翻译模式说明

| 模式 | 说明 | 适用场景 |
|------|------|----------|
| `structure` | 使用 PPStructureV3 进行文档布局识别，自动检测段落边界，整段翻译保证上下文语义连贯 | 文档类图片（论文、报告等） |
| `paragraph` | 使用启发式算法将 OCR 行聚合为段落，整段翻译 | 非文档类图片或 PPStructureV3 不可用时 |
| `line` | 原始行级翻译模式，每行独立翻译 | 效果对比、简单图文 |

### 输出规则

- **不指定 `-o`**：在原目录中，原文件重命名加 `org_` 前缀，翻译后文件用原文件名
- **指定 `-o` 且不同于输入目录**：在输出目录下复制输入目录的子目录结构，不加 `org_` 前缀，翻译后文件直接用原文件名
- **指定 `-o` 且与输入目录相同**：等同于不指定 `-o` 的行为

## 配置说明

### 环境变量

通过 `.env` 文件配置，支持任意 OpenAI 兼容的 LLM API：

| 变量名 | 必填 | 说明 |
|--------|------|------|
| `LLM_API_KEY` | 是 | LLM API 密钥 |
| `LLM_BASE_URL` | 是 | LLM API 基础 URL（如 `https://api.openai.com/v1`） |
| `LLM_MODEL` | 否 | 使用的模型名称（如 `gpt-4o`） |

### 中文字体

程序会按优先级自动搜索以下中文字体路径：

1. `/usr/share/fonts/truetype/chinese/NotoSansSC[wght].ttf` (Linux)
2. `/usr/share/fonts/truetype/noto-serif-sc/NotoSerifSC-Regular.ttf` (Linux)
3. `/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc` (Linux)
4. `/usr/share/fonts/truetype/lxgw-wenkai/LXGWWenKai-Regular.ttf` (Linux)
5. `/System/Library/Fonts/PingFang.ttc` (macOS)
6. `C:/Windows/Fonts/simhei.ttf` (Windows)
7. `C:/Windows/Fonts/msyh.ttc` (Windows)

如果系统中没有以上字体，请安装 `Noto Sans SC` 或其他中文字体。

### Ubuntu/Debian 安装中文字体

```bash
sudo apt install fonts-noto-cjk
```

## 项目结构

```
image-translate/
├── image-translate.py   # 主程序（单文件）
├── pyproject.toml       # uv 项目配置 & 依赖声明
├── .env.example         # 环境变量样例
├── .env                 # 环境变量配置（需自行创建，已加入 .gitignore）
├── README.md            # 项目文档
└── .gitignore           # Git 忽略规则
```

## 依赖说明

| 依赖 | 版本 | 用途 |
|------|------|------|
| `paddlepaddle` | 3.0.0 | PaddlePaddle 深度学习框架 |
| `paddleocr` | - | OCR 文字识别 & 文档布局分析（PPStructureV3） |
| `opencv-python` | - | 图像读写与处理 |
| `numpy` | - | 数值计算 |
| `Pillow` | - | 图像绘制（中文文字渲染） |
| `python-dotenv` | - | .env 环境变量加载 |
| `openai` | - | OpenAI 兼容 API 客户端，用于 LLM 翻译 |

## 常见问题

### PaddlePaddle 安装失败

PaddlePaddle 3.0.0 在 PyPI 上可能未提供所有平台的预编译包。遇到安装问题时，可尝试以下方案：

**CPU 版本**：

```bash
uv pip install paddlepaddle==3.0.0 -f https://www.paddlepaddle.org.cn/packages/stable/cpu/
```

**GPU 版本（CUDA 11.8）**：

```bash
uv pip install paddlepaddle-gpu==3.0.0 -f https://www.paddlepaddle.org.cn/packages/stable/cu118/
```

**GPU 版本（CUDA 12.3）**：

```bash
uv pip install paddlepaddle-gpu==3.0.0 -f https://www.paddlepaddle.org.cn/packages/stable/cu123/
```

### PPStructureV3 初始化失败

如果 PPStructureV3 不可用，程序会自动回退到启发式段落聚合模式（`paragraph`），无需手动干预。

### 中文文字显示为方块

说明系统缺少中文字体，请参考上方"中文字体"章节安装字体。

### LLM API 超时

程序默认 LLM 请求超时为 600 秒（10 分钟）。如果使用推理模型（如 o1 系列），响应时间可能较长，属于正常现象。如需调整，请修改源码中的 `LLM_TIMEOUT` 常量。

## 支持的图片格式

`.jpg` `.jpeg` `.png` `.bmp` `.tiff` `.tif` `.webp`

## License

MIT

提示及测试： hootoovv
设计及实现：GLM5.1 Agent @ https://chat.z.ai/
