# Colab Toolkit

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leoli-dev/colab-toolkit/blob/main/cosyvoice3/cosyvoice3_colab.ipynb)

面向 **Google Colab**（如 Google AI Pro：每月 200 算力单元 + 5TB Google Drive）的云端 GPU 部署与省算力自动化脚本仓库。

采用 **Public Code + Private Drive** 隔离架构：公开仓库只保存通用脚本、Notebook 与 `.example` 模板；所有个人音视频样本、私有批处理配置、模型权重缓存与 API 凭据均严格隔离在本地或你的 **Google Drive / Colab Secrets** 中。

## 目录结构

```text
colab-toolkit/
├── .githooks/
│   └── pre-commit              # 提交前自动扫描密钥、本地路径与未清空的 Notebook 输出
├── .gitignore                  # 严格排除密钥、本地配置、音视频样本、模型权重与缓存
├── .env.example                # 环境变量模板（真实 .env 不会被提交）
├── README.md
├── common/
│   └── colab_utils.py          # 通用工具：挂载 Drive、GPU 检测、软链缓存、自动 runtime.unassign()
├── scripts/
│   └── check_public_safety.py  # 公开仓库安全自检脚本（secrets / PII / .ipynb 输出 / .gitignore 探针）
└── cosyvoice3/
    ├── cosyvoice3_colab.ipynb  # CosyVoice 3 一键 Colab 笔记本（支持 WebUI & 批处理自动关机）
    ├── batch_infer.py          # 命令行/批处理推理脚本（读 config.local.json 生成音频并存盘）
    ├── launch_webui.py         # WebUI 启动包装器（自动开启 Gradio share=True 公网临时链接）
    └── config.example.json     # 批处理任务配置模板（复制为 config.local.json 放 Drive 或本地使用）

（另有 taleshelf/ 目录：TaleShelf 五模型统一 Google Drive 批处理运行器，见 taleshelf/README.md）
```

## 核心设计原则（省算力 + 数据持久化 + 隐私隔离）

1. **5TB Google Drive 作为私有持久化工作区**：
   - 模型权重缓存至 `MyDrive/ColabWorkspace/<Project>/models/`，避免每次冷启动反复下载消耗 GPU 时长。
   - 个人参考干声放在 `MyDrive/ColabWorkspace/<Project>/inputs/`，生成产物写入 `MyDrive/ColabWorkspace/<Project>/outputs/`，个人批处理配置可放在 `MyDrive/ColabWorkspace/<Project>/config.local.json`（均不进入 Git）。
2. **用完即毁（零空转扣费）**：
   - `batch_auto_shutdown` 模式运行结束并确认写入 Drive 后，自动调用 `google.colab.runtime.unassign()` 销毁虚拟机。
3. **硬件选型建议**：
   - **CosyVoice 3 (0.5B)**：推理仅需 ~6–8GB 显存，Colab 选择 **T4 (15GB)** 性价比最高（约 1.1–1.7 单元/小时），或选择 **L4 (24GB)**。无需使用 A100。

## 安全与隐私隔离规范（Public Repo 红线）

1. **禁止提交任何敏感与个人文件**：
   - `.env*`（除 `.env.example`）、`config.local.*`、`*.local.*`、`secrets/`、`private/`、`inputs/`、`outputs/`、`local_drive/`、音视频文件、模型权重均已由 `.gitignore` 屏蔽。
2. **云端密钥只用 Colab Secrets**：
   - 如未来使用需要鉴权的模型，在 Colab 左侧 **Secrets**（钥匙图标）中添加 `HF_TOKEN` / `MODELSCOPE_API_TOKEN`，通过 `google.colab.userdata.get(...)` 读取，严禁写死在代码或 Notebook 中。
3. **提交前必须保持 `.ipynb` 输出清空**：
   - 运行输出可能包含 Drive 目录结构、临时 `gradio.live` 地址或异常堆栈中的路径/凭据。
   - 启用并运行本地预检钩子：
     ```bash
     git config core.hooksPath .githooks
     python3 scripts/check_public_safety.py
     ```

## 推送到 GitHub Public Repo 与使用

```bash
cd ~/Code/colab-toolkit
python3 scripts/check_public_safety.py
git status
gh repo create colab-toolkit --public --source=. --remote=origin --push
```

推送后无需给 Colab 授权 GitHub 私有仓库权限，直接点击顶部 **Open in Colab** 徽章（或通过 `文件 -> 打开笔记本 -> GitHub` 搜索 `leoli-dev/colab-toolkit`）即可打开并运行 `cosyvoice3/cosyvoice3_colab.ipynb`。

## License

本仓库**代码**以 [MIT License](LICENSE) 开源（Copyright (c) 2026 Leo Li (leoli-dev)）。

**模型权重不在本仓分发**，且分别受各自上游 HuggingFace 仓库许可证约束（部分模型仅限研究/非商用用途），下载与商用前请逐一核对上游条款：

- CosyVoice 3 — [`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)
- VoxCPM 2 — [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2)
- IndexTTS 2.5 — [`IndexTeam/IndexTTS-2.5`](https://huggingface.co/IndexTeam/IndexTTS-2.5)
- Qwen3-TTS — [`Qwen/Qwen3-TTS-12Hz-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)
- OmniVoice — [`k2-fsa/OmniVoice`](https://huggingface.co/k2-fsa/OmniVoice)
