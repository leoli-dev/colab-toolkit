# Colab Toolkit (Private Workspace)

专为 **Google AI Pro**（每月 200 Colab 算力单元 + 5TB Google Drive）定制的云端 GPU 部署与省算力自动化脚本仓库。

## 目录结构

```text
colab-toolkit/
├── .gitignore                  # 严格排除密钥、本地配置、音视频样本、模型权重与缓存
├── .env.example                # 环境变量模板（真实 .env 不会被提交）
├── README.md
├── common/
│   └── colab_utils.py          # 通用工具：挂载 Drive、GPU 检测、自动清理销毁 runtime.unassign()
└── cosyvoice3/
    ├── cosyvoice3_colab.ipynb  # CosyVoice 3 一键 Colab 笔记本（支持 WebUI & 批处理自动关机）
    ├── batch_infer.py          # 命令行/批处理推理脚本（读 config.local.json 生成音频并存盘）
    ├── launch_webui.py         # WebUI 启动包装器（自动开启 Gradio share=True 公网临时链接）
    └── config.example.json     # 批处理任务配置模板（复制为 config.local.json 使用）
```

## 核心设计原则（省算力 + 数据持久化）

1. **5TB Google Drive 作为持久化存储**：
   - 模型权重缓存至 `MyDrive/ColabWorkspace/<Project>/models/`，避免每次冷启动反复下载消耗 GPU 时长。
   - 生成的音频/视频直接写入 `MyDrive/ColabWorkspace/<Project>/outputs/`，防止断开运行时后临时盘数据丢失。
2. **用完即毁（零空转扣费）**：
   - 批处理模式运行结束并确认写入 Drive 后，自动调用 `google.colab.runtime.unassign()` 销毁虚拟机。
3. **硬件选型建议**：
   - **CosyVoice 3 (0.5B)**：推理仅需 ~6–8GB 显存，Colab 选择 **T4 (15GB)** 性价比最高（约 1.1–1.7 单元/小时），或选择 **L4 (24GB)**。无需使用 A100。

## 准备推送到 GitHub Private Repo

当前仓库已在本地初始化并配置好 `.gitignore`。推送到你的 GitHub **私有仓库** 前，先检查 `git status` 确认无敏感文件：

```bash
cd ~/Code/colab-toolkit
git status
```

使用 GitHub CLI 创建私有仓库并推送（推荐）：

```bash
gh repo create colab-toolkit --private --source=. --remote=origin --push
```

或者手动在 GitHub 网页新建一个 **Private** 仓库后关联推送：

```bash
git remote add origin git@github.com:<你的用户名>/colab-toolkit.git
git branch -M main
git push -u origin main
```

> **提示**：推送到 GitHub Private Repo 后，在 Google Colab 中点击 `文件 -> 打开笔记本 -> GitHub`，勾选 **包含私有代码库（Include private repos）** 即可直接打开并运行本仓库的 `.ipynb`。
