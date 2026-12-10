# TaleShelf · 五模型统一 Google Drive 批处理运行器

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leoli-dev/colab-toolkit/blob/main/taleshelf/taleshelf_worker.ipynb)

在 **Google Colab**（T4 / L4 即可）上按需直接加载五个独立开源 TTS 模型，消费 TaleShelf 服务端发布到 **Google Drive** 的批量配音任务，逐节合成 MP3 并原子写回，全部完成后自动 `runtime.unassign()` 释放实例。**绕开任何桌面 Hub 壳层**，单 Notebook 开箱即用。

## 快速开始

1. 在 TaleShelf 中开启 `Batch Process`，攒好章节后点击「发布到 Google Drive」（TaleShelf TTS-18 侧完成）。
2. 点上方 **Open in Colab** 徽章（GPU 类型选 T4 或 L4）。
3. 依次运行 4 个 Cell：配置与挂载 Drive → 安装基础依赖 → 运行 Worker → 查看摘要并自动销毁。
4. 本地自托管的 TaleShelf Worker 会在 Colab 合成期间轮询 `outbox/`，**边算边下载**已完成的章节并送入外部 STT。

> **REPO_REF**：Notebook Cell 1 的 `REPO_REF` 参数（默认 `main`）决定拉取本仓的哪个分支/tag/commit。在本运行器合入 `main` 之前，请把它设为包含 `taleshelf/` 目录的分支名（如 `colab-01-taleshelf-runner`）或具体 commit SHA；合入后保持 `main` 即可。

Colab 被抢占或手动中断后，重新运行同一 Notebook 即可**从断点的下一节继续**（已交付/已被消费的节自动跳过）。

## Drive 目录约定

```text
MyDrive/ColabWorkspace/
├── models/<model_key>/            # 五模型权重缓存（仅首次从 HuggingFace 下载，跨次运行复用；
│                                  #   以 .snapshot_complete 标记判定完整，中断的半截缓存会自动续传）
└── TaleShelf/batches/<batch_id>/  # 批次交换区（协议 v1，由 TaleShelf 发布 / 本 Worker 回写）
    ├── refs/<file_sha256>.wav     # 去重后的参考声音（TaleShelf 上传）
    ├── manifest.json              # 批次任务单（protocol_version == 1）
    ├── READY.json                 # 全部上传完毕后才出现；Worker 只处理带此标记的批次
    ├── progress.json              # Worker 心跳：{status, active_model, current_job_id, chunk_done, chunk_total, updated_at_ms}
    └── outbox/
        ├── section_<job_id>.mp3         # 先写 .tmp 再 fsync + rename，原子落盘
        ├── section_<job_id>.done.json   # {job_id, sha256, byte_size, duration_ms, chunk_durations_ms}
        └── section_<job_id>.acked       # TaleShelf 已消费标记（见下方「断点续跑与 acked」）
```

### 断点续跑与 acked（防「边算边删」重复合成）

TaleShelf（TTS-18）为了不在云盘滞留个人音频，会在**下载成功并落库后**立即删除该节的 `section_<job_id>.mp3` 与 `section_<job_id>.done.json`，并写入轻量确认标记 `outbox/section_<job_id>.acked`（内容 `{"acked_at_ms": ..., "sha256": ...}`）。因此本 Worker 的跳过条件为：

- `section_<job_id>.done.json` 存在（本 Worker 已交付、服务端尚未消费），**或**
- `section_<job_id>.acked` 存在（服务端已消费）。

两种状态都不会重复合成；整批完成后由 TTS-18 清理整个批次目录。若 outbox 中只剩孤立 MP3（无 `.done.json` 也无 `.acked`），视为未完成，会重新合成并覆盖。

### 时长字段说明

`chunk_durations_ms` 中每一块的时长**包含其后插入的 300ms 块间静音**（最后一块除外），因此 `sum(chunk_durations_ms) ~= duration_ms`（逐块四舍五入可能相差 ±1–2ms）。`duration_ms` 是 **PCM 采样时长**（按样本数精确计算），不是 `ffprobe` 读出的容器时长——libmp3lame 会引入编码器延迟与尾帧填充（例如本地实测 0.500s PCM 编码后 `ffprobe` 报告约 0.552s）。

## 支持的五个模型（model_key）

| model_key | HuggingFace 仓库 | 参考声音 | 说明 |
|---|---|---|---|
| `cosyvoice3` | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | 必需 | 复用本仓已在 Colab T4 / Python 3.13 实机验证的依赖过滤与 `soundfile` I/O 方案，zero-shot 克隆 |
| `voxcpm2` | `openbmb/VoxCPM2` | 必需 | `reference_audio` + `transcript` 高保真克隆 |
| `indextts2` | `IndexTeam/IndexTTS-2.5` | 必需 | prompt WAV + 转写文本 zero-shot |
| `qwen3-tts` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | 可选 | `requires_reference_voice=false`，可不带参考声音 |
| `omnivoice` | `k2-fsa/OmniVoice` | 可选 | `requires_reference_voice=false`，可不带参考声音 |

> **许可提示**：本仓库代码以 MIT 许可开源（见根目录 [LICENSE](../LICENSE)）；五个模型的**权重不在本仓分发**，分别受各自上游 HuggingFace 仓库许可证约束（部分仅限研究/非商用用途），下载与商用前请逐一核对上游 LICENSE 条款。

每个模型在一轮运行中**只加载一次显存**：Worker 会跨所有待处理批次全局按 `model_key` 聚合任务，同一模型的章节（哪怕分属多个批次）全部合成完毕后才 `unload()` + `gc.collect()` + `torch.cuda.empty_cache()`，再加载下一个模型。除 `cosyvoice3` 外，其余四个 Runner 为按各自公开 API 编写的封装，**真实 GPU 联调属于外部验收项**（见仓库 backlog COLAB-01 / QA）。所有 Runner 的音频输出都要通过运行时校验（采样率范围 `[8000, 192000]`、无 NaN/Inf、峰值振幅在 `(1e-5, 2.0]`、非空文本不得全零静音），违规即报错且**不会**写出 `.done.json`——宁可失败也不静默交付错误音频。

## Worker 行为与出错语义

- **断点续跑**：`.done.json` 或 `.acked` 已存在的节自动跳过（见上）。
- **原子输出**：MP3 与 `.done.json` 均先写 `.tmp_*` → `fsync` → `rename`，服务端不会读到半成品；批次目录被服务端取消删除后 Worker 不会将其重建。
- **成功自动销毁**：全部批次完成（或无待处理批次）且 `AUTO_SHUTDOWN=true` 时，刷新缓冲后 `runtime.unassign()`。
- **出错保留**：任何节失败或批次级错误（如 `protocol_version` 不符、缺参考声音、音频校验不通过）默认**保留运行时**并打印完整堆栈；重跑即续传。表单开关 `DESTROY_ON_ERROR=true` 可改为出错也销毁。
- 「出错保留排查 / 成功自动销毁」的实现范式见本仓公开文件 [cosyvoice3/batch_infer.py](../cosyvoice3/batch_infer.py) 与 [cosyvoice3/cosyvoice3_colab.ipynb](../cosyvoice3/cosyvoice3_colab.ipynb)。

## 本地测试

```bash
python3 taleshelf/tests/test_worker.py     # Fake Runner 协议/断点/心跳/校验/销毁策略全场景
python3 scripts/check_public_safety.py     # 公开仓安全门禁
```

测试在系统临时目录模拟 Drive 交换区，不依赖 GPU、不写入仓库。

## 隐私与安全

本目录为公开仓库内容：不包含任何书籍正文、参考声音、私人路径或密钥。个人数据只存在于你自己的 Google Drive；如需 HuggingFace 令牌，请在 Colab **Secrets** 中添加 `HF_TOKEN`，代码不会硬编码任何凭据。
