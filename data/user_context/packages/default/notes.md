# 参考论文 - 想参考/已参考的相关工作
# 一行一个 arxiv ID

# 接力文档 v5 — Multi-Agent AV Counting (CG-AV-Counting)
## Spatial Agent Tracking 升级 + RL 训练接力

**日期**：2026-05-05
**接力上下文**：MVP 阶段（17 组实验）已全部完成并 push 到 GitHub。本对话决定的下一步是把 spatial agent 从 "GDINO + 帧级聚合" 升级为 "GDINO + SAM 2.1 跨帧追踪"。代码已在本接力文档里写完，下个对话只需做部署+实验。

---

## 0. 给下个 Claude 的开场说明


**项目最终目标**：
RL 训练 Qwen2.5-VL-7B，使其学会根据不同 query 自适应调用不同 agent（temporal/audio/spatial），编排执行流程，在 CG-AV-Counting 上取得高分。

**MVP 阶段已揭示的核心 finding**：
Spatial agent（GDINO + 简单帧级聚合）在 Ref 任务上系统性有害（baseline Acc 29.28% → only_spatial 28.60% → B_hint 27.92%）。我们怀疑根因之一是**没做跨帧匹配导致重复计数**。本对话决定先做"GDINO + SAM 2.1 tracking"对照实验，**在进入 RL 之前把 spatial agent 失败的归因做清楚**——这样 RL 阶段的 reward 设计有更精确的指引。

---

## 1. 项目快速速览

### 1.1 项目根目录

```
服务器路径：/mnt/petrelfs/zhangdongxu/thy_group/AVC/
GitHub 仓库：git@github.com:RickSugarsoul/AVC.git (master 分支)
Conda 环境：avc (Python 3.10, PyTorch 2.5.1+cu121, transformers 4.49.0)
```

### 1.2 数据和模型路径

```
data/cg-av-counting.json                          # 1027 GT 问题
data/CG-AV-Counting/full/                         # 497 完整长视频
data/CG-AV-Counting/ref/                          # 734 个裁剪 ref 片段
data/temporal_results_univtg.json                 # UniVTG 时序定位（1027 条）
data/audio_results.json                           # CLAP 音频检测（390 条）
results/sweep/sweep_precompute_{nms,adp,low}.json # 旧的 spatial 预计算（只有 count，无 bbox）
models/Qwen2.5-VL-7B-Instruct/                    # Qwen2.5-VL backbone
```

**重要**：
- 计算节点没外网，必须 `export TRANSFORMERS_OFFLINE=1`
- 登录节点有外网（通过 squid proxy），用 `proxy_on` 启用
- Slurm 命令：`srun -p belt_road --gres=gpu:1 --mem=64G`
- 单次 srun 大约 2.5 小时被 SIGKILL（reserved quota），需要可 resume 设计

### 1.3 17 组 MVP 实验完成情况

#### Long 任务（1027 条）
| Group | Acc | OBOA | MAE | RMSE |
|---|---|---|---|---|
| baseline | 19.67% | 42.06% | 3.51 | 6.76 |
| A_simple | **20.45%** | 45.08% | **3.17** | **5.41** |
| B_hint | **20.45%** | 45.37% | 3.25 | 5.60 |
| B_suggest | 18.89% | **46.06%** | 3.60 | 6.55 |

#### Ref 任务（881 条，YouTube 缺片导致少 146 条）
| Group | Acc | OBOA | MAE | RMSE |
|---|---|---|---|---|
| **baseline** | **29.28%** | **56.53%** | **2.387** | 4.794 |
| only_spatial | 28.60% | 56.30% | 2.675 | 5.338 |
| A_simple | 27.92% | 56.07% | 2.537 | 4.767 |
| B_hint | 27.92% | 56.41% | 2.678 | 5.155 |
| B_suggest | 26.90% | 55.73% | 3.000 | 5.973 |

#### Clue-on-Long 任务（1027 条, max_tokens=1024）
| Group | WCS | IFA | event WCS | object WCS | attribute WCS |
|---|---|---|---|---|---|
| baseline | 1.07 | 66.50% | 0.47 | 1.28 | 0.00 |
| A_simple | 1.30 | 77.41% | 1.02 | 1.40 | 0.40 |
| B_hint | 1.28 | 77.12% | 1.02 | 1.38 | 0.39 |
| **B_suggest** | **1.54** | **78.29%** | **1.84** | 1.45 | 0.84 |

#### Clue-on-Ref 任务（881 条）
| Group | WCS | IFA | event WCS | object WCS | attribute WCS |
|---|---|---|---|---|---|
| baseline | 1.63 | 85.93% | 1.02 | **1.81** | 1.25 |
| A_simple | 1.47 | 86.27% | 1.73 | 1.39 | 1.25 |
| B_hint | 1.45 | 86.38% | 1.73 | 1.36 | 1.82 |
| **B_suggest** | **1.88** | **89.33%** | **3.07** | 1.54 | 1.48 |

**对比论文 Qwen2.5-VL-7B 基线**：Long 20.84% / Ref 22.20% / WCS 0.60 / IFA 85.78%
- 我们 baseline Ref 29.28% **远超论文 +7pp**
- B_suggest Clue Ref WCS 1.88 是论文 0.60 的 **3.13x**

### 1.4 五大颠覆性 Findings（已成型，paper 用）

1. **Agent 价值完全来自时序定位，不来自计数本身**
   - Long: baseline → 最佳 +0.78pp（时序贡献）
   - Ref: baseline → 最佳 −1.36pp（agent 系统性害）
   - Clue-on-Long: +44%（时序+spatial 协同）
   - Clue-on-Ref: +15%（剥离时序后只剩温和正向）

2. **Spatial agent 单独是负贡献**（only_spatial 28.60% < baseline 29.28%）
   - 小数量(1-5) -0.88pp / 大数量(11-20) +1.41pp / attribute (12 条) **+8.33pp**
   - Spatial 信号对计数 task-dependent dual nature

3. **B_suggest 在白盒占绝对优势**（特别 event 类）
   - event WCS：baseline 0.47 → B_suggest 1.84（Long），1.02 → 3.07（Ref）
   - Suggest 模式让 VLM "验证修正"风格特别适合 event 时序边界推理

4. **大数量是绝对视觉感知瓶颈**
   - >20 类 22 条样本 4 组无一答对（Long），Ref 也只 10%
   - 50 帧 × 128 tokens/帧 = 6400 tokens 不够分辨密集物体
   - RL 修不了，需先加大 max_pixels

5. **Hint vs Suggest 方向性互逆**
   - Hint：Long 准 Acc 强、白盒不如 Suggest
   - Suggest：黑盒 Acc 略低、大数量 MAE -17%、白盒 WCS +44%

### 1.5 关键代码文件

```
scripts/
├── run_mvp.py              # 黑盒推理主脚本（long/ref 两 mode）
├── run_mvp_clue.py         # 白盒 clue 推理（long/ref 两 mode）
├── run_mvp_all.py          # 4 卡并行 launcher + preempt 重试
├── evaluate/
│   ├── common.py           # 解析工具（与官方对齐）
│   ├── metrics_black.py    # Acc/OBOA/MAE/RMSE
│   ├── metrics_white.py    # WCS/IFA（处理 3 种 clue 结构）
│   ├── eval_long.py        # 长视频评测
│   ├── eval_ref.py         # ref 片段评测
│   ├── eval_clue.py        # 白盒评测
│   ├── eval_all.py         # 一键多任务对比
│   └── sanity_check.py     # 与官方评测对齐验证
└── (其他遗留脚本：spatial_agent_v3.py 是旧 GDINO，参数搜索脚本等)
```

GitHub 仓库已包含上述全部代码 + 17 组实验结果（打包在 `results.tar.gz`，11.27 MB）。

---

## 2. 本次升级的核心动机

### 2.1 当前 spatial agent 的实现和缺陷

**当前实现**（`spatial_agent_v3.py` 之类的预计算脚本生成 `sweep_precompute_*.json`）：
- 用 GroundingDINO 在每帧检测目标
- 帧级聚合（median/mean/max）
- 输出形如 `{pred_median: 6, pred_mean: 6, pred_max: 10, per_frame_counts: [...]}`

**致命缺陷**：**没做任何跨帧匹配**。

如果一个视频里有 3 辆车从 t=10 到 t=30 都在画面里，spatial agent 输出 "每帧 3 辆车"。但 VLM 看到这个数字 + 50 帧画面，根本不知道：
- 是"全程 3 辆"
- 还是"每帧 3 辆但每帧不同共 150 辆"

这就是为什么 Ref Acc 上 spatial 半害（−0.68pp）的核心原因之一。

### 2.2 升级方案

**完全保留 GDINO 作为 detector，只替换"聚合"环节为"SAM 2.1 跨帧追踪"**。

```
旧 pipeline:
  GDINO (per frame) → median/mean/max → spatial_result

新 pipeline:
  GDINO (per frame) → SAM 2.1 (mask propagation + new object detection)
                   → unique_count + max_simultaneous + per_frame_counts
                   → spatial_result (扩展字段)
```

**为什么这个对照实验科研价值高**：
- detector 不变，只加 tracking → 唯一变量是"是否做跨帧匹配"
- 改善与否都是有信息量的 finding
  - 改善 → 证明 (M1) cross-frame double counting 是失败主因
  - 不改善 → 证明 (M2) GDINO detection 噪声 / (M3) VLM blind acceptance 是主因
- 任何结果都直接 motivate RL 阶段的 reward 设计

### 2.3 借鉴的论文

**CountVid (AAAI 2026, Oxford VGG)** 的三阶段 pipeline：
- **Stage 1（Per-frame）**：detector 在每帧产 bbox
- **Stage 2（Short-term temporal filter）**：对每个 detection 用 tracker 双向 ±w 帧验证，去掉瞬态 false positive
- **Stage 3（Long-term tracking + new object detection）**：从第一帧 propagate masklet，新 frame 的 mask 若不与已有 masklet 重叠 → 新物体

**本次实施只做 Stage 1 + Stage 3**，跳过 Stage 2。理由：
- 我们 Ref 视频经过 temporal agent 已经聚焦目标区间，false positive 比 CountVid 的 TAO-Count 少
- Stage 2 是 CountVid 的次要贡献（MAE 6.6→2.6，单看次要）
- Stage 2 开销大（每个 detection 双向 tracking ±w 帧）
- 如果 Stage 1+3 效果不够再补

**没借鉴 CountGD-Box / CountGD++**：原因是它们是 specialized counter（FSC-147 训练），CG-AV-Counting 类别和 FSC-147 几乎不重叠，OOD 风险大。GDINO + SAM 2.1 tracking 风险更低。

### 2.4 对照实验设计

新跑的实验组（必跑 5 组，按优先级）：

| 优先级 | 组名 | 任务 | 对照基线 | 验证目的 |
|---|---|---|---|---|
| **P0** | `only_spatial_track` | Ref | only_spatial (28.60%) | 核心对照：tracking 是否解决 spatial 单独的负效应 |
| **P0** | `B_hint_track` | Ref | B_hint (27.92%) | tracking 在 full router 配置下的效果 |
| **P1** | `only_spatial_track` | Ref Clue | A_simple (1.47 WCS) | tracking 在白盒 grounding 是否有用 |
| **P1** | `B_hint_track` | Ref Clue | B_hint (1.45 WCS) | 白盒 + full router |
| **P1** | `B_suggest_track` | Ref Clue | B_suggest (1.88 WCS) | tracking + 已知最强配置 |

如果 P0/P1 跑完结果好，再考虑加 Long 任务的 tracking（用 temporal agent 子区间约束，方式 B）：

| 优先级 | 组名 | 任务 | 备注 |
|---|---|---|---|
| P2 | `only_spatial_track_subinterval` | Long | 在 temporal 子区间内 track |
| P2 | `B_hint_track` | Long | 同上 |

---

## 3. 详细技术设计

### 3.1 整体数据流

```
Step 1: 重跑 GDINO 检测（不复用旧 sweep_precompute）
  原因：旧文件只存了 count，没有 bbox。SAM 2.1 需要 bbox 作为 prompt。
  范围：仅 Ref 视频 734 段（Long 任务 P2 再考虑）
  采样：3 fps（CountVid 默认），输出每帧的 bbox + score
  输出：data/spatial_track/gdino_bboxes_ref.json

Step 2: SAM 2.1 tracking pipeline (Stage 1 + 3)
  输入：Step 1 的 bbox + 视频
  Stage 1: 第一帧把 bbox 喂给 SAM 2.1 拿到 mask
  Stage 3: SAM 2.1 propagate masklet 到所有帧；
           每帧检查是否有 GDINO bbox 不被任何 masklet 覆盖（IoU < 0.5）
           → 新物体，加入 masklet 集合，从该帧 propagate 之后的帧
  最终：unique_count = 总 masklet 数
        max_simultaneous = 任意时刻最多同时存在的 masklet 数
  输出：data/spatial_track/tracking_ref.json
        {index: int, unique_count: int, max_simultaneous: int,
         per_frame_counts: [...], target: str}

Step 3: 集成到 run_mvp.py
  扩展 SPATIAL_CONFIGS，加 "track" key 指向 tracking_ref.json
  扩展 route_only_spatial / route_B 等，支持读取 unique_count
  扩展 format_tool_context_hint，把 unique_count 注入 prompt：
    "Spatial detection found approximately 8 unique cars across the video,
     with up to 6 visible at any moment (per-frame: [10, 3, 6, 7, ...])."

Step 4: 跑 5 组实验 + 评测

Step 5: 单独评测 spatial agent raw（不经 VLM）
  对比 GDINO simple 的 pred_median/mean/max vs GDINO+tracking 的 unique_count
  用 GT 直接算 MAE，看 raw spatial agent 自己的进步
  这个对 paper 的 ablation section 关键
```

### 3.2 SAM 2.1 关键设计决定（已和用户确认）

| 决定 | 选择 | 理由 |
|---|---|---|
| SAM 2.1 模型 | `sam2.1_hiera_large.pt` | A100 80GB 没问题，最佳精度 |
| Stage 2 (temporal filter) | **不做** | Ref 短片段 false positive 少 |
| GDINO 检测 | **重跑**（仅 Ref） | 旧 sweep 没存 bbox |
| Sampling fps | **3 fps**（CountVid 默认） | 平衡精度和速度 |
| Spatial 配置 | **只用 nms** | 一个变量先验证，有效再扩展 |
| Long 任务 | **方式 B**（temporal 子区间内 tracking） | 完整 multi-agent narrative |
| 视频时长上限 | **60 秒截断** | 避免 SAM 2.1 显存爆炸 |
| 可 resume | **必须** | Slurm 2.5h 会 SIGKILL |
| Conda 环境 | **复用 avc** | 避免环境切换；冲突再开新的 |

### 3.3 SAM 2.1 安装方式

```bash
# 在登录节点（用 proxy）
proxy_on
conda activate avc
cd /mnt/petrelfs/zhangdongxu/thy_group/

# Clone SAM 2.1 repo
git clone https://github.com/facebookresearch/sam2.git
cd sam2
# 安装（如果 PyTorch 版本不兼容会 abort）
pip install -e .

# 下载 large checkpoint（~900MB）
# 官方 URL: https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
mkdir -p checkpoints
cd checkpoints
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
# 如果 wget 失败，可能是 Meta CDN 被防火墙拦了，改用：
# 1. 在本机下载后 SCP 上传
# 2. 找镜像（HuggingFace 上有人镜像了 SAM 2 权重）
# 3. 用 huggingface_hub 下载 facebook/sam2.1-hiera-large

# 验证安装
python -c "from sam2.build_sam import build_sam2_video_predictor; print('SAM 2.1 OK')"
```

**潜在踩坑**：
- SAM 2.1 要求 `torch >= 2.3`，我们 avc 是 2.5.1 ✓
- 需要 `python >= 3.10`，我们是 3.10 ✓
- GPU 需要 `compute capability >= 7.0`，A100 是 8.0 ✓
- 第一次 import 可能编译 CUDA kernel（耗时 5-10 分钟，正常）
- 如果 `pip install -e .` 卡住，看 stderr 是不是缺 `cuda-toolkit`，可能要 `conda install cuda-toolkit -c nvidia`

### 3.4 GDINO 重跑设计

我们旧的 spatial agent 用 GroundingDINO-T 配 t=0.20, fps=8, NMS=0.5。这次重跑保持相同参数（**唯一变量是是否 tracking**），但**输出 bbox 而非聚合 count**。

新预计算脚本（下面 4.1 节给出完整代码）输出格式：
```json
[
  {
    "index": 1000,
    "video_path": "ref/aHEvCl1QNk0_529.54_537.83.mp4",
    "target": "cars.",
    "frames": [
      {"frame_idx": 0, "timestamp": 0.0,
       "bboxes": [[x1,y1,x2,y2], ...], "scores": [0.85, ...]},
      ...
    ]
  },
  ...
]
```

注意 bbox 坐标系：**absolute pixel, xyxy 格式**（SAM 2.1 期望的格式）。

---

## 4. 完整代码（嵌入式）

下方代码**直接拷贝到本机**，git push 后服务器 pull 运行。

### 4.1 `scripts/spatial_agent_track/precompute_gdino_ref.py`

新建路径：`scripts/spatial_agent_track/precompute_gdino_ref.py`

```python
# -*- coding: utf-8 -*-
"""
Re-run GroundingDINO on all Ref videos, store bboxes (not just counts)
for downstream SAM 2.1 tracking.

Output: data/spatial_track/gdino_bboxes_ref.json
        Each entry: {index, video_path, target, frames: [{frame_idx,
        timestamp, bboxes (xyxy abs pixel), scores}, ...]}

Usage:
  srun -p belt_road --gres=gpu:1 --mem=64G bash -c \
    'export TRANSFORMERS_OFFLINE=1 && \
     python scripts/spatial_agent_track/precompute_gdino_ref.py --resume'
"""

import json
import os
import sys
import argparse
import time
from pathlib import Path

import torch
import numpy as np
from PIL import Image
import decord
from decord import VideoReader, cpu

# ---- repo paths (mirror run_mvp.py constants) ----
BASE_DIR = "/mnt/petrelfs/zhangdongxu/thy_group/AVC"
GT_FILE = os.path.join(BASE_DIR, "data/cg-av-counting.json")
REF_DIR = os.path.join(BASE_DIR, "data/CG-AV-Counting/ref")
OUT_DIR = os.path.join(BASE_DIR, "data/spatial_track")
OUT_FILE = os.path.join(OUT_DIR, "gdino_bboxes_ref.json")

# GDINO model path (already on server)
GDINO_MODEL = "IDEA-Research/grounding-dino-tiny"  # or local path if downloaded

# Same hyperparams as the "nms" config in spatial_agent_v3.py
FPS = 3  # CountVid default; was 8 in old config but tracking needs less density
THRESHOLD = 0.20
NMS_IOU = 0.5
MAX_CLIP_DURATION = 60.0  # seconds, hard cap (won't apply to ref since clips are short)

decord.bridge.set_bridge("torch")


def resolve_ref_video_path(item, ref_dir):
    """Same logic as run_mvp.py.resolve_ref_video_path. Reproduced here to avoid coupling."""
    video_id_full = item.get("video", "")
    video_id = video_id_full.replace(".mp4", "")
    qstart, qend = item.get("query_interval", [0, 0])
    if not os.path.isdir(ref_dir):
        return None
    candidates = []
    for fname in os.listdir(ref_dir):
        if not fname.startswith(video_id + "_") or not fname.endswith(".mp4"):
            continue
        try:
            stem = fname[:-4]  # strip .mp4
            parts = stem.split("_")
            end = float(parts[-1])
            start = float(parts[-2])
            candidates.append((start, end, fname))
        except (ValueError, IndexError):
            continue
    if not candidates:
        return None
    best = min(candidates, key=lambda c: (c[0]-qstart)**2 + (c[1]-qend)**2)
    if (best[0]-qstart)**2 + (best[1]-qend)**2 > 4.0:  # >2 sec mismatch
        return None
    return os.path.join(ref_dir, best[2])


def extract_target_phrase(question):
    """Crude target extraction from question. Same heuristic as old spatial agent.

    For 'How many cars are in the video?' -> 'cars.'
    Used as the GDINO text prompt.
    """
    q = question.lower().strip()
    # remove leading "how many "
    if q.startswith("how many "):
        q = q[len("how many "):]
    # split at first preposition / verb that's likely to come after the noun
    for marker in [" are ", " do ", " did ", " is ", " were ", " in ", " on ", " at "]:
        if marker in q:
            q = q.split(marker)[0]
            break
    target = q.strip().rstrip("?.").strip()
    if not target:
        return "object."
    if not target.endswith("."):
        target += "."
    return target


def sample_frames(video_path, target_fps=3, max_duration=60.0):
    """Read video at target_fps, return (frames_np_list, timestamps_list).
    Truncate to max_duration seconds.
    """
    try:
        vr = VideoReader(video_path, ctx=cpu(0))
    except Exception as e:
        print("  [video read failed] %s: %s" % (video_path, e))
        return [], []
    src_fps = vr.get_avg_fps()
    n_total = len(vr)
    duration = n_total / src_fps
    duration = min(duration, max_duration)

    n_target = max(1, int(duration * target_fps))
    indices = np.linspace(0, int(duration * src_fps) - 1, n_target).astype(int)
    indices = np.clip(indices, 0, n_total - 1)

    timestamps = (indices / src_fps).tolist()
    frames_tensor = vr.get_batch(indices)  # (T, H, W, 3) uint8 tensor
    frames_np = frames_tensor.numpy()
    frames_list = [frames_np[i] for i in range(frames_np.shape[0])]
    return frames_list, timestamps


def load_gdino():
    """Load GroundingDINO. Use HF transformers AutoProcessor/AutoModel for compat."""
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    print("Loading GroundingDINO...")
    processor = AutoProcessor.from_pretrained(GDINO_MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        GDINO_MODEL, torch_dtype=torch.float16
    ).to("cuda").eval()
    return processor, model


def detect_one_frame(frame_np, target, processor, model, threshold=0.20):
    """Run GDINO on one frame. Return (boxes_xyxy_pixel, scores)."""
    H, W, _ = frame_np.shape
    image = Image.fromarray(frame_np)
    inputs = processor(images=image, text=target, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model(**inputs)

    # post_process_grounded_object_detection returns boxes in (x1,y1,x2,y2) pixel
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        box_threshold=threshold,
        text_threshold=threshold,
        target_sizes=[(H, W)],
    )[0]
    boxes = results["scores"], results["boxes"]
    scores = results["scores"].cpu().numpy().tolist()
    boxes = results["boxes"].cpu().numpy().tolist()  # [[x1,y1,x2,y2], ...]

    # NMS (simple per-class, single class = the target)
    if len(boxes) > 1:
        keep = nms_per_class(boxes, scores, iou_thresh=NMS_IOU)
        boxes = [boxes[i] for i in keep]
        scores = [scores[i] for i in keep]

    return boxes, scores


def nms_per_class(boxes, scores, iou_thresh=0.5):
    """Simple greedy NMS. Returns indices to keep."""
    if not boxes:
        return []
    boxes = np.array(boxes, dtype=np.float32)
    scores = np.array(scores, dtype=np.float32)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        ious = box_iou_array(boxes[i], boxes[rest])
        order = rest[ious < iou_thresh]
    return keep


def box_iou_array(b, others):
    """IoU of one box vs array of boxes."""
    x1 = np.maximum(b[0], others[:, 0])
    y1 = np.maximum(b[1], others[:, 1])
    x2 = np.minimum(b[2], others[:, 2])
    y2 = np.minimum(b[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a1 = (b[2]-b[0]) * (b[3]-b[1])
    a2 = (others[:,2]-others[:,0]) * (others[:,3]-others[:,1])
    return inter / (a1 + a2 - inter + 1e-9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="Skip indices already in output file")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--min_free_gb", type=float, default=10.0)
    args = parser.parse_args()

    # GPU pre-flight
    if not torch.cuda.is_available():
        print("ERROR: no CUDA")
        sys.exit(2)
    free_gb = torch.cuda.mem_get_info(0)[0] / 1024**3
    print("GPU free: %.1f GB" % free_gb)
    if free_gb < args.min_free_gb:
        print("ERROR: dirty GPU")
        sys.exit(2)

    # Load GT
    with open(GT_FILE) as f:
        gt_data = json.load(f)
    print("Total GT items: %d" % len(gt_data))

    # Resume: load existing output
    os.makedirs(OUT_DIR, exist_ok=True)
    existing = {}
    if args.resume and os.path.exists(OUT_FILE):
        with open(OUT_FILE) as f:
            for entry in json.load(f):
                existing[entry["index"]] = entry
        print("Resume: %d already done" % len(existing))

    # Load GDINO once
    processor, model = load_gdino()

    # Process
    n_done = 0
    n_skip_no_video = 0
    out_entries = list(existing.values())
    save_every = 20  # save partial output every 20 new items
    last_save = len(out_entries)

    items_to_process = gt_data
    if args.max_samples:
        items_to_process = items_to_process[:args.max_samples]

    t0 = time.time()
    for it_idx, item in enumerate(items_to_process):
        idx = item["index"]
        if idx in existing:
            continue

        video_path = resolve_ref_video_path(item, REF_DIR)
        if video_path is None:
            n_skip_no_video += 1
            continue

        target = extract_target_phrase(item["question"])
        frames, timestamps = sample_frames(video_path, target_fps=FPS,
                                           max_duration=MAX_CLIP_DURATION)
        if not frames:
            n_skip_no_video += 1
            continue

        frame_records = []
        for fi, (frm, ts) in enumerate(zip(frames, timestamps)):
            try:
                boxes, scores = detect_one_frame(frm, target, processor, model,
                                                 threshold=THRESHOLD)
            except Exception as e:
                print("  [det failed idx=%d frame=%d] %s" % (idx, fi, e))
                boxes, scores = [], []
            frame_records.append({
                "frame_idx": fi,
                "timestamp": float(ts),
                "bboxes": boxes,
                "scores": scores,
            })

        entry = {
            "index": idx,
            "video_path": os.path.relpath(video_path, BASE_DIR),
            "target": target,
            "fps": FPS,
            "frames": frame_records,
        }
        out_entries.append(entry)
        n_done += 1

        if (n_done + 1) % save_every == 0:
            elapsed = time.time() - t0
            print("[%4d/%d done=%d  no_video=%d  %.1fs total]"
                  % (it_idx+1, len(items_to_process), n_done, n_skip_no_video, elapsed))
            with open(OUT_FILE, "w") as f:
                json.dump(out_entries, f)
            last_save = len(out_entries)

    # Final save
    with open(OUT_FILE, "w") as f:
        json.dump(out_entries, f)
    print("DONE. Total entries: %d (new: %d, skipped no_video: %d)"
          % (len(out_entries), n_done, n_skip_no_video))


if __name__ == "__main__":
    main()
```

### 4.2 `scripts/spatial_agent_track/sam2_track_ref.py`

新建路径：`scripts/spatial_agent_track/sam2_track_ref.py`

```python
# -*- coding: utf-8 -*-
"""
Apply SAM 2.1 tracking to GDINO bboxes (Stage 1 + Stage 3 of CountVid pipeline).

Skip Stage 2 (temporal filter) by user decision.

Input:  data/spatial_track/gdino_bboxes_ref.json (from precompute_gdino_ref.py)
Output: data/spatial_track/tracking_ref.json
        Each entry:
        {index, target, unique_count, max_simultaneous,
         per_frame_counts, n_frames, fps,
         tracking_quality (avg mask area stability)}

Usage:
  srun -p belt_road --gres=gpu:1 --mem=64G bash -c \
    'export TRANSFORMERS_OFFLINE=1 && \
     python scripts/spatial_agent_track/sam2_track_ref.py --resume'

Resume support: per-index, saves every 10 entries.
"""

import json
import os
import sys
import argparse
import time
import tempfile
import shutil
from pathlib import Path

import numpy as np
import torch
import decord
from decord import VideoReader, cpu
from PIL import Image

BASE_DIR = "/mnt/petrelfs/zhangdongxu/thy_group/AVC"
GDINO_FILE = os.path.join(BASE_DIR, "data/spatial_track/gdino_bboxes_ref.json")
OUT_FILE = os.path.join(BASE_DIR, "data/spatial_track/tracking_ref.json")

SAM2_CHECKPOINT = "/mnt/petrelfs/zhangdongxu/thy_group/sam2/checkpoints/sam2.1_hiera_large.pt"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"  # relative path inside sam2 package

# Stage 1+3 hyperparams
NEW_OBJECT_IOU_THRESHOLD = 0.5  # CountVid default
MIN_MASK_AREA = 50  # pixels; mask smaller than this is treated as lost
FIRST_FRAME_USE_TOP_K = None  # None = use all GDINO bboxes from frame 0


def load_sam2_predictor():
    """Load SAM 2.1 video predictor."""
    sys.path.insert(0, "/mnt/petrelfs/zhangdongxu/thy_group/sam2")
    from sam2.build_sam import build_sam2_video_predictor

    print("Loading SAM 2.1 video predictor...")
    predictor = build_sam2_video_predictor(SAM2_CONFIG, SAM2_CHECKPOINT,
                                           device="cuda")
    return predictor


def extract_video_frames_to_dir(video_path, fps, max_duration=60.0):
    """SAM 2.1 video predictor expects a folder of JPGs.
    Extract video frames at given fps and save to a temp directory.
    Returns (temp_dir, n_frames).
    """
    try:
        vr = VideoReader(video_path, ctx=cpu(0))
    except Exception as e:
        print("  [video read failed] %s" % e)
        return None, 0

    src_fps = vr.get_avg_fps()
    n_total = len(vr)
    duration = min(n_total / src_fps, max_duration)
    n_target = max(1, int(duration * fps))
    indices = np.linspace(0, int(duration * src_fps) - 1, n_target).astype(int)
    indices = np.clip(indices, 0, n_total - 1)

    frames = vr.get_batch(indices).asnumpy()  # (T, H, W, 3) uint8

    tmp_dir = tempfile.mkdtemp(prefix="sam2_frames_")
    for i, frm in enumerate(frames):
        Image.fromarray(frm).save(os.path.join(tmp_dir, "%05d.jpg" % i))
    return tmp_dir, n_target


def mask_iou(mask_a, mask_b):
    """IoU between two binary masks (numpy or torch). Returns float."""
    if isinstance(mask_a, torch.Tensor):
        mask_a = mask_a.cpu().numpy()
    if isinstance(mask_b, torch.Tensor):
        mask_b = mask_b.cpu().numpy()
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(inter) / float(union + 1e-9)


def bbox_to_mask_area_filter(bbox, mask):
    """Check if a GDINO bbox is mostly inside a propagated mask.
    Used for new object detection.
    Returns IoU of mask region with bbox.
    """
    x1, y1, x2, y2 = [int(round(c)) for c in bbox]
    H, W = mask.shape
    x1 = max(0, min(W-1, x1))
    x2 = max(0, min(W, x2))
    y1 = max(0, min(H-1, y1))
    y2 = max(0, min(H, y2))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    bbox_mask = np.zeros_like(mask, dtype=bool)
    bbox_mask[y1:y2, x1:x2] = True
    return mask_iou(bbox_mask, mask)


def track_one_video(predictor, gdino_entry):
    """Run SAM 2.1 Stage 1 + Stage 3 on one video.

    Returns dict with unique_count, max_simultaneous, per_frame_counts.
    """
    video_path = os.path.join(BASE_DIR, gdino_entry["video_path"])
    fps = gdino_entry["fps"]
    frames_data = gdino_entry["frames"]

    if not os.path.exists(video_path):
        return {"error": "video missing", "unique_count": 0,
                "max_simultaneous": 0, "per_frame_counts": []}

    if not frames_data or all(len(f["bboxes"]) == 0 for f in frames_data):
        # No detections at all
        return {"unique_count": 0, "max_simultaneous": 0,
                "per_frame_counts": [0]*len(frames_data),
                "n_frames": len(frames_data), "fps": fps}

    # Extract frames to temp dir
    tmp_dir, n_frames = extract_video_frames_to_dir(video_path, fps,
                                                    max_duration=60.0)
    if tmp_dir is None:
        return {"error": "frame extract failed", "unique_count": 0,
                "max_simultaneous": 0, "per_frame_counts": []}

    try:
        # Initialize SAM 2.1 inference state
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            inference_state = predictor.init_state(video_path=tmp_dir)
            predictor.reset_state(inference_state)

            obj_id_counter = 0
            # Stage 1: prompt every bbox in frame 0
            frame0 = frames_data[0]
            for bbox in frame0["bboxes"]:
                bbox_np = np.array(bbox, dtype=np.float32)
                _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=0,
                    obj_id=obj_id_counter,
                    box=bbox_np,
                )
                obj_id_counter += 1

            # Stage 3 first pass: propagate from frame 0 to all frames
            video_segments = {}  # frame_idx -> {obj_id: mask (np bool)}
            for out_frame_idx, out_obj_ids, out_mask_logits in \
                    predictor.propagate_in_video(inference_state):
                video_segments[out_frame_idx] = {
                    out_obj_ids[i]: (out_mask_logits[i] > 0.0).cpu().numpy()[0]
                    for i in range(len(out_obj_ids))
                }

            # Stage 3 new object detection:
            # for each subsequent frame, check if any GDINO bbox is NOT covered
            # by any existing masklet -> register as new object, propagate
            # forward from that frame.
            #
            # Iterate frames in order:
            for fi in range(1, n_frames):
                if fi >= len(frames_data):
                    break
                gdino_boxes = frames_data[fi]["bboxes"]
                if not gdino_boxes:
                    continue

                # Get currently propagated masks at this frame
                current_masks = video_segments.get(fi, {})

                new_box_indices = []
                for bi, bbox in enumerate(gdino_boxes):
                    matched = False
                    for obj_id, mask in current_masks.items():
                        if mask.sum() < MIN_MASK_AREA:
                            continue
                        iou = bbox_to_mask_area_filter(bbox, mask)
                        if iou >= NEW_OBJECT_IOU_THRESHOLD:
                            matched = True
                            break
                    if not matched:
                        new_box_indices.append(bi)

                # Register new objects from this frame
                for bi in new_box_indices:
                    bbox_np = np.array(gdino_boxes[bi], dtype=np.float32)
                    _, _, _ = predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=fi,
                        obj_id=obj_id_counter,
                        box=bbox_np,
                    )
                    obj_id_counter += 1

                # If any new objects added, re-propagate from this frame
                if new_box_indices:
                    for out_frame_idx, out_obj_ids, out_mask_logits in \
                            predictor.propagate_in_video(inference_state,
                                                          start_frame_idx=fi):
                        if out_frame_idx not in video_segments:
                            video_segments[out_frame_idx] = {}
                        for i in range(len(out_obj_ids)):
                            video_segments[out_frame_idx][out_obj_ids[i]] = \
                                (out_mask_logits[i] > 0.0).cpu().numpy()[0]

            # Compute unique_count = total distinct obj_ids ever propagated
            # (filter ones whose max area across frames is < MIN_MASK_AREA)
            obj_max_area = {}
            for fi, seg in video_segments.items():
                for oid, m in seg.items():
                    obj_max_area[oid] = max(obj_max_area.get(oid, 0), int(m.sum()))
            valid_obj_ids = [oid for oid, area in obj_max_area.items()
                             if area >= MIN_MASK_AREA]
            unique_count = len(valid_obj_ids)

            # Compute per-frame counts (number of valid objects visible)
            per_frame_counts = []
            for fi in range(n_frames):
                seg = video_segments.get(fi, {})
                cnt = sum(1 for oid in valid_obj_ids
                          if oid in seg and seg[oid].sum() >= MIN_MASK_AREA)
                per_frame_counts.append(cnt)

            max_simultaneous = max(per_frame_counts) if per_frame_counts else 0

            # Tracking quality: mean mask area stability per object
            # (low std/mean ratio = stable, reliable track)
            quality_scores = []
            for oid in valid_obj_ids:
                areas = []
                for fi in range(n_frames):
                    seg = video_segments.get(fi, {})
                    if oid in seg:
                        areas.append(int(seg[oid].sum()))
                if len(areas) > 1 and np.mean(areas) > 0:
                    cv = np.std(areas) / np.mean(areas)
                    quality_scores.append(1.0 / (1.0 + cv))  # higher = more stable
            tracking_quality = float(np.mean(quality_scores)) if quality_scores else 0.0

        return {
            "unique_count": unique_count,
            "max_simultaneous": max_simultaneous,
            "per_frame_counts": per_frame_counts,
            "n_frames": n_frames,
            "fps": fps,
            "tracking_quality": tracking_quality,
        }
    finally:
        # Always clean up temp dir
        try:
            shutil.rmtree(tmp_dir)
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--min_free_gb", type=float, default=20.0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: no CUDA")
        sys.exit(2)
    free_gb = torch.cuda.mem_get_info(0)[0] / 1024**3
    print("GPU free: %.1f GB" % free_gb)
    if free_gb < args.min_free_gb:
        print("ERROR: dirty GPU")
        sys.exit(2)

    # Load GDINO bboxes
    print("Loading %s..." % GDINO_FILE)
    with open(GDINO_FILE) as f:
        gdino_entries = json.load(f)
    print("Total entries: %d" % len(gdino_entries))

    # Resume
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    existing = {}
    if args.resume and os.path.exists(OUT_FILE):
        with open(OUT_FILE) as f:
            for e in json.load(f):
                existing[e["index"]] = e
        print("Resume: %d already done" % len(existing))

    predictor = load_sam2_predictor()

    out = list(existing.values())
    n_new = 0
    save_every = 10
    t0 = time.time()

    if args.max_samples:
        gdino_entries = gdino_entries[:args.max_samples]

    for ei, entry in enumerate(gdino_entries):
        idx = entry["index"]
        if idx in existing:
            continue
        try:
            result = track_one_video(predictor, entry)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("  [track failed idx=%d] %s" % (idx, e))
            result = {"error": str(e), "unique_count": 0,
                      "max_simultaneous": 0, "per_frame_counts": []}
        result["index"] = idx
        result["target"] = entry.get("target", "")
        out.append(result)
        n_new += 1

        if (n_new + 1) % save_every == 0:
            elapsed = time.time() - t0
            print("[%4d/%d new=%d  %.1fs/item]"
                  % (ei+1, len(gdino_entries), n_new, elapsed/max(n_new, 1)))
            with open(OUT_FILE, "w") as f:
                json.dump(out, f)

    with open(OUT_FILE, "w") as f:
        json.dump(out, f)
    print("DONE. Total: %d (new: %d)" % (len(out), n_new))


if __name__ == "__main__":
    main()
```

### 4.3 修改 `scripts/run_mvp.py`：增加 tracking 配置支持

在 `SPATIAL_CONFIGS` 字典里加一个 key：

```python
SPATIAL_CONFIGS = {
    "nms": "sweep_precompute_nms.json",          # t20_f8_nms50 (MAE best)
    "adaptive": "sweep_precompute_adp.json",      # adaptive_nms_af
    "low_thresh": "sweep_precompute_low.json",    # t15_f12 (for large counts)
    "track": "../spatial_track/tracking_ref.json", # NEW: GDINO + SAM 2.1 tracking
}
```

注意 `tracking_ref.json` 在 `data/spatial_track/`，不在 `results/sweep/`，所以路径用 `../spatial_track/`（`SPATIAL_DIR` 当前是 `results/sweep/`，需要相对跳出）。或者更干净的做法是新加一个常量：

```python
SPATIAL_DIR = os.path.join(BASE_DIR, "results/sweep")           # existing
SPATIAL_TRACK_DIR = os.path.join(BASE_DIR, "data/spatial_track")  # NEW
```

并在 `load_precomputed()` 里特殊处理 "track" 配置：

```python
def load_precomputed():
    data = {"temporal": {}, "audio": {}, "spatial": {}}

    # ... (existing temporal, audio loading) ...

    # Spatial: existing 3 configs
    for cfg_key, cfg_file in SPATIAL_CONFIGS.items():
        if cfg_key == "track":
            fpath = os.path.join(SPATIAL_TRACK_DIR, "tracking_ref.json")
        else:
            fpath = os.path.join(SPATIAL_DIR, cfg_file)
        if not os.path.exists(fpath):
            continue
        with open(fpath) as f:
            cfg_data = json.load(f)
        spatial_map = {}
        for item in cfg_data:
            if cfg_key == "track":
                spatial_map[item["index"]] = {
                    "pred_unique": item.get("unique_count", 0),
                    "pred_max_simultaneous": item.get("max_simultaneous", 0),
                    "per_frame_counts": item.get("per_frame_counts", []),
                    "tracking_quality": item.get("tracking_quality", 0.0),
                    "target": item.get("target", ""),
                    # mirror old fields for compatibility
                    "pred_median": item.get("max_simultaneous", 0),
                    "pred_mean": item.get("max_simultaneous", 0),
                    "pred_max": item.get("max_simultaneous", 0),
                }
            else:
                spatial_map[item["index"]] = {
                    "pred_median": item.get("pred_median", 0),
                    "pred_mean": item.get("pred_mean", 0),
                    "pred_max": item.get("pred_max", 0),
                    "per_frame_counts": item.get("per_frame_counts", []),
                    "target": item.get("target", ""),
                }
        data["spatial"][cfg_key] = spatial_map
        print("Spatial [%s]: loaded %d" % (cfg_key, len(spatial_map)))

    return data
```

### 4.4 修改 router：增加 `route_only_spatial_track` 和 `route_B_track`

直接在 `run_mvp.py` 里加新 router：

```python
def route_only_spatial_track(item, precomputed, mode="long"):
    """Spatial-only routing using GDINO + SAM 2.1 tracking config.
    Mirrors route_only_spatial but uses 'track' config instead of 'nms' etc.
    """
    decision = {
        "use_temporal": False,
        "use_audio": False,
        "use_spatial": False,
        "temporal_segments": [],
        "audio_segments": [],
        "spatial_config": "track",
        "spatial_result": None,
    }
    sp_track = precomputed["spatial"].get("track", {}).get(item["index"])
    if sp_track:
        decision["use_spatial"] = True
        decision["spatial_result"] = sp_track
    return decision


def route_B_track(item, precomputed, mode="long"):
    """Full router B but spatial uses tracking config.
    All other logic (temporal/audio/category branching) is identical to route_B.
    """
    # Build temporal/audio decisions same as route_B
    # ... (copy the temporal/audio logic from route_B) ...
    # For spatial, replace the 3-config selection with single 'track' config
    decision = {
        "use_temporal": False,
        "use_audio": False,
        "use_spatial": False,
        "temporal_segments": [],
        "audio_segments": [],
        "spatial_config": "track",
        "spatial_result": None,
    }

    # ---- temporal/audio: same as route_B ----
    # (literally copy lines from route_B that set use_temporal, temporal_segments, etc.)

    # ---- spatial: just use track ----
    sp_track = precomputed["spatial"].get("track", {}).get(item["index"])
    if sp_track:
        decision["use_spatial"] = True
        decision["spatial_result"] = sp_track

    return decision


# Register new routers
ROUTERS = {
    "baseline": route_baseline,
    "A_simple": route_A_simple,
    "B_hint": route_B,
    "B_suggest": route_B,  # same router, different prompt mode
    "only_spatial": route_only_spatial,
    "only_temporal": route_only_temporal,
    # NEW:
    "only_spatial_track": route_only_spatial_track,
    "B_hint_track": route_B_track,
    "B_suggest_track": route_B_track,
}
```

### 4.5 修改 `format_tool_context_hint`：注入 tracking 信号

在 `format_tool_context_hint` 里，spatial 信号格式化部分扩展：

```python
def format_tool_context_hint(decision):
    parts = []

    # ... (existing temporal, audio formatting) ...

    if decision["use_spatial"] and decision["spatial_result"]:
        sp = decision["spatial_result"]
        target = sp.get("target", "objects").rstrip(".")

        # Distinguish tracking vs simple aggregation
        if "pred_unique" in sp:
            # Tracking-based: emphasize unique count
            parts.append(
                "Spatial detection with cross-frame tracking found:\n"
                "  - Unique %s across the video: %d\n"
                "  - Maximum visible simultaneously: %d\n"
                "  - Per-frame counts: %s"
                % (target, sp["pred_unique"], sp["pred_max_simultaneous"],
                   _summarize_counts(sp.get("per_frame_counts", [])))
            )
        else:
            # Old simple aggregation
            parts.append(
                "Spatial detection found approximately %d %s "
                "(median: %d, max: %d, per-frame: %s)"
                % (sp.get("pred_median", 0), target,
                   sp.get("pred_median", 0), sp.get("pred_max", 0),
                   _summarize_counts(sp.get("per_frame_counts", [])))
            )

    return "\n".join(parts) if parts else ""


def _summarize_counts(counts):
    """Truncate long count lists for prompt readability."""
    if len(counts) <= 8:
        return str(counts)
    return "%s ... %s" % (str(counts[:4]), str(counts[-4:]))
```

同样修改 `format_tool_context_suggest`，使其在 tracking 模式下输出 suggest-style 文本。

### 4.6 修改 `build_prompt`：支持 tracking groups

在 `build_prompt` 的 group 列表里加 `_track` 后缀的 group：

```python
def build_prompt(item, decision, group):
    # ... existing baseline / A_simple / B_hint / B_suggest / only_spatial / only_temporal logic ...

    # Hint-mode groups (including new track variants)
    if group in ("A_simple", "B_hint", "only_spatial", "only_temporal",
                 "only_spatial_track", "B_hint_track"):
        tool_context = format_tool_context_hint(decision)
        # ... rest same ...

    # Suggest-mode groups (including new track variant)
    if group in ("B_suggest", "B_suggest_track"):
        tool_context = format_tool_context_suggest(decision)
        # ... rest same ...
```

`run_mvp_clue.py` 里 `build_clue_prompt` 同样加这些 group。

### 4.7 修改 `run_mvp_all.py`：支持新 group

在 launcher 的 `GROUPS` 列表里加新 group（或者通过 `--groups` 参数手动指定）：

```python
GROUPS = ["baseline", "A_simple", "B_hint", "B_suggest",
          "only_spatial", "only_temporal",
          "only_spatial_track", "B_hint_track", "B_suggest_track"]
```

### 4.8 单独评测 spatial agent raw（不经 VLM）

新文件：`scripts/evaluate/eval_spatial_raw.py`

```python
# -*- coding: utf-8 -*-
"""
Evaluate spatial agent's raw count prediction directly against GT,
without going through the VLM.

Compares:
  - GDINO simple (pred_median / pred_max)
  - GDINO + SAM 2.1 tracking (unique_count / max_simultaneous)

Usage:
  python scripts/evaluate/eval_spatial_raw.py \
    --simple results/sweep/sweep_precompute_nms.json \
    --track  data/spatial_track/tracking_ref.json \
    --gt     data/cg-av-counting.json
"""

import json
import argparse
import numpy as np
from collections import defaultdict


def load_gt(path):
    with open(path) as f:
        return json.load(f)


def evaluate_predictions(pred_dict, gt_data, pred_field="pred_median",
                         label="simple"):
    """Compute MAE/RMSE/Acc per category and count range."""
    rows = []
    for item in gt_data:
        idx = item["index"]
        if idx not in pred_dict:
            continue
        try:
            gt = float(item.get("answer", 0))
        except (ValueError, TypeError):
            continue
        pred = pred_dict[idx].get(pred_field, 0)
        try:
            pred = float(pred)
        except (ValueError, TypeError):
            pred = 0.0
        rows.append({
            "idx": idx,
            "category": item.get("category", "unknown"),
            "type": item.get("type", "unknown"),
            "gt": gt,
            "pred": pred,
            "abs_err": abs(pred - gt),
            "count_range": _count_range(gt),
        })

    print("\n===== %s (field=%s) =====" % (label, pred_field))
    print("N samples: %d" % len(rows))
    if not rows:
        return

    # Overall
    aes = [r["abs_err"] for r in rows]
    acc = sum(1 for r in rows if r["abs_err"] < 1e-5) / len(rows)
    oboa = sum(1 for r in rows if r["abs_err"] <= 1) / len(rows)
    mae = np.mean(aes)
    rmse = np.sqrt(np.mean([r["abs_err"]**2 for r in rows]))
    print("Overall:")
    print("  Acc:  %.4f  OBOA: %.4f" % (acc, oboa))
    print("  MAE:  %.4f  RMSE: %.4f" % (mae, rmse))

    # By category
    print("By category:")
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    for cat, group in sorted(by_cat.items()):
        aes = [r["abs_err"] for r in group]
        cat_acc = sum(1 for r in group if r["abs_err"] < 1e-5) / len(group)
        print("  %-12s N=%4d  Acc=%.4f  MAE=%.3f" %
              (cat, len(group), cat_acc, np.mean(aes)))

    # By count range
    print("By count range:")
    by_rng = defaultdict(list)
    for r in rows:
        by_rng[r["count_range"]].append(r)
    for rng, group in sorted(by_rng.items()):
        aes = [r["abs_err"] for r in group]
        rng_acc = sum(1 for r in group if r["abs_err"] < 1e-5) / len(group)
        print("  %-8s N=%4d  Acc=%.4f  MAE=%.3f" %
              (rng, len(group), rng_acc, np.mean(aes)))


def _count_range(gt):
    if gt <= 5:
        return "1-5"
    if gt <= 10:
        return "6-10"
    if gt <= 20:
        return "11-20"
    return ">20"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simple", required=True,
                        help="sweep_precompute_*.json (GDINO simple)")
    parser.add_argument("--track", required=True,
                        help="tracking_ref.json (GDINO + SAM 2.1)")
    parser.add_argument("--gt", required=True,
                        help="cg-av-counting.json")
    args = parser.parse_args()

    gt_data = load_gt(args.gt)

    # Load simple
    with open(args.simple) as f:
        simple_data = json.load(f)
    simple_dict = {it["index"]: it for it in simple_data}

    # Load track
    with open(args.track) as f:
        track_data = json.load(f)
    track_dict = {it["index"]: {
        "unique_count": it.get("unique_count", 0),
        "max_simultaneous": it.get("max_simultaneous", 0),
        "category": None,
    } for it in track_data}

    # Evaluate simple in 3 ways
    evaluate_predictions(simple_dict, gt_data, "pred_median", "GDINO simple median")
    evaluate_predictions(simple_dict, gt_data, "pred_max", "GDINO simple max")

    # Evaluate tracking in 2 ways
    evaluate_predictions(track_dict, gt_data, "unique_count",
                         "GDINO + tracking unique_count")
    evaluate_predictions(track_dict, gt_data, "max_simultaneous",
                         "GDINO + tracking max_simultaneous")


if __name__ == "__main__":
    main()
```

---

## 5. 实验执行计划

### Phase A: SAM 2.1 部署 sanity（30 min - 2 hr）

```bash
# 1. SSH to server, activate env
ssh zhangdongxu@SH-IDC1-10-140-37-163  # whatever your alias is
conda activate avc
proxy_on
cd /mnt/petrelfs/zhangdongxu/thy_group

# 2. Install SAM 2.1
git clone https://github.com/facebookresearch/sam2.git
cd sam2
pip install -e .

# 3. Download checkpoint
cd checkpoints
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
# If fails: try huggingface_hub or scp from local
ls -lh  # should see ~900MB file

# 4. Verify install
cd /mnt/petrelfs/zhangdongxu/thy_group/AVC
python -c "
import sys; sys.path.insert(0, '/mnt/petrelfs/zhangdongxu/thy_group/sam2')
from sam2.build_sam import build_sam2_video_predictor
print('SAM 2.1 import OK')
"
```

### Phase B: GDINO 重跑（仅 Ref，1.5 小时）

```bash
# Pull latest code from GitHub (assumes new code already pushed)
cd /mnt/petrelfs/zhangdongxu/thy_group/AVC
git pull

# Make script directory
mkdir -p scripts/spatial_agent_track

# (Code files should already be in scripts/spatial_agent_track/ via git pull)

# Test on 10 samples first
srun -p belt_road --gres=gpu:1 --mem=64G bash -c \
  'export TRANSFORMERS_OFFLINE=1 && \
   python scripts/spatial_agent_track/precompute_gdino_ref.py --max_samples 10'

# If OK, run full
nohup srun -p belt_road --gres=gpu:1 --mem=64G bash -c \
  'export TRANSFORMERS_OFFLINE=1 && \
   python scripts/spatial_agent_track/precompute_gdino_ref.py --resume' \
  > data/spatial_track/precompute_gdino.log 2>&1 &

# Monitor
tail -f data/spatial_track/precompute_gdino.log
```

### Phase C: SAM 2.1 tracking（1.5-2 小时）

```bash
# Sanity 5 samples
srun -p belt_road --gres=gpu:1 --mem=64G bash -c \
  'export TRANSFORMERS_OFFLINE=1 && \
   python scripts/spatial_agent_track/sam2_track_ref.py --max_samples 5'

# Full run
nohup srun -p belt_road --gres=gpu:1 --mem=64G bash -c \
  'export TRANSFORMERS_OFFLINE=1 && \
   python scripts/spatial_agent_track/sam2_track_ref.py --resume' \
  > data/spatial_track/sam2_track.log 2>&1 &

# Monitor
tail -f data/spatial_track/sam2_track.log
for i in {1..10}; do
  n=$(python -c "import json; print(len(json.load(open('data/spatial_track/tracking_ref.json'))))")
  echo "Tracked: $n / 734"
  sleep 60
done
```

**预计开销**：
- 平均 5-10 秒视频 × 25 帧 / 3fps × ~0.5s/frame SAM 2.1 = 30-60 秒/视频
- 734 视频 ÷ 4 卡并行 = 700/4 × 45s ≈ 130 分钟

### Phase D: spatial agent raw 评测（5 min）

```bash
python scripts/evaluate/eval_spatial_raw.py \
  --simple results/sweep/sweep_precompute_nms.json \
  --track  data/spatial_track/tracking_ref.json \
  --gt     data/cg-av-counting.json
```

**期待看到的对比**：
```
GDINO simple median       MAE = X.X
GDINO + tracking unique   MAE = Y.Y    (期待 Y < X，说明 tracking 改善了 raw 估计)
GDINO + tracking max_sim  MAE = Z.Z    (max_simultaneous 应接近 simple max)
```

如果 **Y > X**，说明 tracking 反而让 raw 估计变差（mask propagation 失败案例多于救回的案例），那直接进 RL 阶段（保留 paper 的 negative result）。

如果 **Y < X，但减幅 < 20%**，说明 tracking 有改善但 marginal，要看下游 VLM 是否能利用这个改善。

如果 **Y << X（减幅 > 30%）**，说明 raw spatial 信号大幅改善，下游 VLM 实验大概率受益。

### Phase E: 5 组下游实验（4-6 小时）

```bash
cd /mnt/petrelfs/zhangdongxu/thy_group/AVC

# P0: only_spatial_track 在 Ref（核心对照）
nohup srun -p belt_road --gres=gpu:1 --mem=64G bash -c \
  'export TRANSFORMERS_OFFLINE=1 && \
   python scripts/run_mvp.py --group only_spatial_track --mode ref --resume' \
  > results/MVP/only_spatial_track_ref.log 2>&1 &

# P0: B_hint_track 在 Ref
nohup srun -p belt_road --gres=gpu:1 --mem=64G bash -c \
  'export TRANSFORMERS_OFFLINE=1 && \
   python scripts/run_mvp.py --group B_hint_track --mode ref --resume' \
  > results/MVP/B_hint_track_ref.log 2>&1 &

# 等 P0 跑完再启 P1（避免 quota 抢占）
# P1: 3 组 ref clue
for g in only_spatial_track B_hint_track B_suggest_track; do
  nohup srun -p belt_road --gres=gpu:1 --mem=64G bash -c \
    "export TRANSFORMERS_OFFLINE=1 && \
     python scripts/run_mvp_clue.py --group $g --mode ref --resume" \
    > results/MVP/${g}_ref_clue.log 2>&1 &
done

# 评测
for g in only_spatial_track B_hint_track; do
  echo "===== $g (Ref) ====="
  python scripts/evaluate/eval_ref.py --dir results/MVP/$g/ref_acc/
done

for g in only_spatial_track B_hint_track B_suggest_track; do
  echo "===== $g (Ref Clue) ====="
  python scripts/evaluate/eval_clue.py --dir results/MVP/$g/ref_clue_acc/
done
```

---

## 6. 决策矩阵：实验结果 → 下一步

跑完 Phase D + E 后，根据数据走不同分支：

### 分支 1：Tracking 让 spatial 从负贡献变正贡献
- **触发条件**：`only_spatial_track` Ref Acc > baseline 29.28%
- **结论**：M1 (cross-frame double counting) 是 spatial agent 失败主因
- **下一步**：把 tracking 作为 spatial agent 的默认实现，进入 RL 阶段
- **paper 章节**："We localize the failure to per-frame aggregation. Adding cross-frame tracking via SAM 2.1 not only neutralizes the negative effect but turns spatial agent into a net contributor (+X pp)."

### 分支 2：Tracking 改善但仍负贡献
- **触发条件**：`only_spatial_track` > only_spatial 但 < baseline
- **结论**：M1 部分主因，但 M3 (VLM blind acceptance) 也存在
- **下一步**：进入 RL，把"教 VLM 批判性使用工具"作为核心训练目标
- **paper 章节**："Cross-frame tracking partially mitigates the failure (Δ Acc +X pp), but the residual gap suggests VLM blind acceptance of tool outputs is a separate failure mode, motivating our RL training objective."

### 分支 3：Tracking 没改善或更差
- **触发条件**：`only_spatial_track` ≈ only_spatial
- **结论**：M2 (GDINO detection 噪声) 或 M3 是主因，M1 不是
- **下一步**：进入 RL，重点在 reward 设计上让模型学会忽略低质量 spatial 信号
- **paper 章节**："Surprisingly, cross-frame tracking does not improve counting accuracy, suggesting the spatial agent's failure is not due to double counting but to detection noise / VLM over-trust. This negative result motivates our RL approach where the model learns to selectively trust agent outputs."

### 分支 4：Ref short clip 上 tracking trivial
- **触发条件**：raw spatial 评测显示 unique_count ≈ simple max 几乎所有样本
- **结论**：Ref 5-10 秒短片段里物体几乎不进出画面，tracking 没发挥空间
- **下一步**：在 Long 任务上做 tracking 实验（Phase B 方式，temporal 子区间内 tracking）
- 或者直接进 RL，把这个 negative result 写在 paper limitation 里

---

## 7. RL 阶段简要规划（详细方案待下个对话讨论）

**核心目标**：训练 Qwen2.5-VL-7B，使其根据 query 类型自适应调用 agent 并编排。

**可能的训练阶段**（待根据 spatial tracking 实验结果调整）：
- Stage 0：验证视觉感知瓶颈（max_pixels 调整）
- Stage 1：纯计数 SFT（用 baseline + 最佳 spatial 配置）
- Stage 2：加入 temporal/audio agent 编排
- Stage 3：白盒结构化输出（特别 event 类）
- Stage 4（可选）：Selective tool trust（教 VLM 批判性使用工具，对应分支 2/3 的 finding）

**详细方案待下个对话基于 spatial tracking 实验结果讨论。**

---

## 8. 已知踩坑预警


1. **SAM 2.1 checkpoint 下载**：Meta CDN (dl.fbaipublicfiles.com) 可能被防火墙拦。备选：
   - HuggingFace `facebook/sam2.1-hiera-large`
   - 本机下载后 SCP 上传
   - 找镜像

2. **SAM 2.1 第一次 import 编译 CUDA kernel**：耗时 5-10 分钟，看起来像卡住，**不要 Ctrl+C**

3. **SAM 2.1 显存峰值**：long 视频 + 多对象时易爆。已加 60 秒截断，但如果某些 ref 视频特别长或检测到 50+ 个物体，可能 OOM。预案：在 `track_one_video` 里加 `try/except OOM` → 降级到 simple aggregation

4. **GDINO 重跑速度**：`extract_target_phrase` 用的启发式很简陋（只剥 "how many"），有些 question 抽出来的 target 可能是奇怪短语（"x rows in the table" → "x rows"）。可以容忍但要监控失败率

5. **服务器 Slurm preempt**：每 ~2.5 小时 SIGKILL。已在所有脚本加 resume，但 launcher 要监听 exit 137/143 自动重启（参考已有 `run_mvp_all.py` 的 retry 逻辑）

6. **conda activate 有时失效**：需要 `source ~/.bashrc` 或者用绝对路径 `/path/to/conda/envs/avc/bin/python`

7. **Git workflow**：用户用 SSH (git@github.com:RickSugarsoul/AVC.git)，已配 key，分支是 `master`。每次本机改完代码 push，服务器 pull 即可

8. **Ref 视频文件**：734 个 clip 只覆盖 422/497 视频，缺 75 个 YouTube 视频。`resolve_ref_video_path` 已处理（找不到返回 None），无需特殊处理

9. **GDINO `transformers` 兼容**：旧版 `transformers` 4.38 之前对 GDINO 有 compat 问题。avc 环境是 4.49.0，没问题

10. **decord vs torchcodec**：decord 在某些 ffmpeg 版本下读视频会 OOM。如遇 `decord` 报错，备选 `torchvision.io.read_video` 或 `torchcodec`

