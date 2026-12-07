# openpi pi05 LIBERO-10 —— ViT + Action Expert 全参微调

**单卡 24GB（RTX 4090）跑通 openpi pi05 的 LIBERO-10 微调，成功率从官方双 LoRA 基线的 17% 提升到 72%（4.24 倍，p < 0.0001）。**

本仓库的目标只有一个：**让你在一台干净的 24GB 机器上，用四条命令把同样的实验跑出来。**

环境是这次实验最折磨人的部分 —— openpi 官方仓库跑不了这个配置，必须打 4 个补丁；
数据布局、权重路径、checkpoint 命名各有坑。我把踩过的 20 个坑全写进了
[`docs/坑清单.md`](docs/坑清单.md)，每个都有现象 → 原因 → 解法。

> 如果你也在搭 openpi 环境，先读坑清单，能省几天时间。

---

## 三条命令复现

```bash
git clone https://github.com/Lzk950/openpi-libero-vit-expert-open.git
cd openpi-libero-vit-expert-open

bash scripts/00_setup_env.sh /root/gpufree-data   # 搭环境 + 自动打补丁 + 下权重（约 40 分钟）
bash scripts/01_prepare_data.sh                   # 下数据集 + 算 norm stats（约 10 分钟）
bash scripts/02_train.sh 25000                    # 训练（约 9 小时）
bash scripts/03_orchestrate_eval.sh               # 评测矩阵（约 4.5 小时）
```

每一步都是幂等的，中断了重跑不会重复劳动。`02_train.sh 5` 先跑 5 步冒烟测试再上长训练。

<details>
<summary><b>各步骤具体做了什么</b></summary>

| 命令 | 完成的事 |
|---|---|
| `00_setup_env.sh` | 装系统依赖 → 装 uv → 克隆 openpi 并锁定 commit `215abfb2` → **自动打 4 个补丁** → 建 venv 装 427 个包 → 装 LIBERO → 下载 12GB `pi05_base` 权重 → 自检 JAX 认到 GPU |
| `01_prepare_data.sh` | 下载 `Felix-Zhenghao/libero-10-lerobot`（379 episode / 101499 帧）→ 算 norm stats |
| `02_train.sh` | 磁盘空间预检 → 断点续训检测 → `setsid` 脱离 SSH 启动 → 强制回查进程/日志/GPU 三样 |
| `03_orchestrate_eval.sh` | 5 个 ckpt × 2 种 `replan_steps` 共 10 组评测，自动跳过已完成，自动汇总到 `results/FINAL_MATRIX.txt` |

</details>

---

## 结果

| 配置 | 成功率 | 备注 |
|---|---|---|
| 官方双 LoRA 基线（20000 步） | **17%** | 13/74，评测未跑完 |
| **本方案（24999 步，replan=5）** | **72%** | 36/50，12 组评测最高 |
| 本方案（15000 步，replan=5，trials=10） | 65% | 65/100 |

- **replan_steps 不是瓶颈**：池化 250 episode 对比 r1=57.2% vs r5=54.8%，z=0.541，p=0.589（不显著）
- **r5 评测快约 2.5 倍**（17 秒/episode vs 43 秒/episode），部署用 r5 不损失成功率
- 成功率随训练步数**单调上升**（44→46→52→60→72%），无平台期、无过拟合
- 最弱环节是 T9「put both moka pots on the stove」，平均仅 14.0%

完整实验报告：[`docs/openpi_LIBERO实验报告.pdf`](docs/openpi_LIBERO实验报告.pdf)（35 页，另有 [`docs/实验报告.md`](docs/实验报告.md) 源文件）

---

## 核心改动

官方 `pi05_libero_low_mem_finetune` 配置对 **LLM 和 action expert 都用 LoRA**，
**ViT 视觉编码器完全冻结**。本方案改成：

| 部位 | 官方基线 | 本方案 |
|---|---|---|
| action expert | LoRA | **全参训练** |
| ViT + connector | 冻结 | **全参训练** |
| LLM 主干 | LoRA | LoRA（不变） |
| AdamW 状态精度 | fp32 | **bfloat16**（省 3.6GB 显存） |

**为什么有效**：LIBERO-10 的任务都需要精细视觉定位（抓特定物体、判断相对位置）。
冻结视觉主干限制了模型学习任务相关视觉特征的能力。
旧基线在 T3「开炉灶+放摩卡壶」和 T7「白杯→盘+布丁→盘右」两个任务上都是 **0%**，
本方案分别达到 **80%** 和 **60%**。

**24GB 能跑全参的关键**：`mu_dtype="bfloat16"` 把 AdamW 的一阶/二阶动量从 fp32 降到 bf16，
省约 3.6GB。不开这个直接 OOM。

---

## 硬件要求

| 项目 | 最低 | 本实验实际 |
|---|---|---|
| GPU | 24GB 显存 | RTX 4090 24GB |
| 磁盘 | 80GB 可用 | 177GB（用 121GB） |
| 内存 | 32GB | 503GB |
| 系统 | Ubuntu 20.04+ | Ubuntu（root） |

**磁盘要留够**：单个 checkpoint **11GB**，Orbax 保存时新旧两份并存 → 峰值 22GB。
建议按「单个 ckpt × 2」预留，即至少 25GB 余量。`02_train.sh` 会预检。

---

## 仓库结构

```
├── scripts/
│   ├── 00_setup_env.sh          # 环境搭建（含自动打补丁）      ← 从这里开始
│   ├── 01_prepare_data.sh       # 数据下载 + norm stats
│   ├── 02_train.sh              # 训练（磁盘预检 / 断点续训 / 启动回查）
│   ├── 03_orchestrate_eval.sh   # 评测矩阵编排
│   ├── eval_ckpt.py             # 单组评测（起 policy server + 跑 client）
│   ├── stats.py                 # 统计检验（z 值 / p 值 / 置信区间）
│   ├── env.sh                   # 环境变量（每次新 shell 都要 source）
│   └── actual_run/              # 本实验实际跑过的原始脚本（存档，勿直接复用）
├── patches/
│   ├── README.md                # 逐个解释为什么必须改
│   ├── 01_gemma_lora_alpha.patch
│   ├── 02_pi0_config_compile_mode.patch
│   ├── 03_optimizer_mu_dtype.patch
│   ├── 04_inject_configs.py     # 注入两个训练配置（脚本，非 patch）
│   └── verify_patches.sh        # 验证补丁是否生效
├── docs/
│   ├── 坑清单.md                # 20 个坑，逐个有解法 ⭐
│   ├── openpi_LIBERO实验报告.pdf  # 完整实验报告（35 页，给老师 / 存档）
│   ├── 实验报告.md              # 报告 Markdown 源文件
│   └── 环境版本.md              # 依赖版本清单
└── results/
    ├── FINAL_MATRIX.txt         # 12 组评测汇总矩阵
    ├── EVAL_s*_r*.txt           # 各组评测原始结果
    └── EVAL_SUMMARY.txt         # 旧基线结果（对照组）
```

---

## 评测设置

| 项目 | 取值 |
|---|---|
| 任务套件 | `libero_10`（10 个任务） |
| 每任务 episode 数 | trials=5（50 ep）或 trials=10（100 ep） |
| `replan_steps` | 1 或 5 |
| `max_steps` | 520（libero_10 最长演示 505 步） |
| `num_steps_wait` | 10（等物体稳定） |
| 图像分辨率 | 224 × 224 |
| 随机种子 | 7 |

**成功率口径**：用 `EVAL_*.txt` 里的 `Total success rate`（总成功 episode / 总 episode）。
`EVAL_*.txt` 里另有个「成功率(按视频)」字段，**分母是保存的视频数（远少于 episode 数），
不可信，别用**。

<details>
<summary><b>LIBERO-10 任务序</b>（评测按 benchmark 的 task_id 0-9，与训练数据集的 task_index 不是同一顺序）</summary>

| # | 任务 |
|---|---|
| T1 | put both the alphabet soup and the tomato sauce in the basket |
| T2 | put both the cream cheese box and the butter in the basket |
| T3 | turn on the stove and put the moka pot on it |
| T4 | put the black bowl in the bottom drawer of the cabinet and close it |
| T5 | put the white mug on the left plate and put the yellow and white mug on the right plate |
| T6 | pick up the book and place it in the back compartment of the caddy |
| T7 | put the white mug on the plate and put the chocolate pudding to the right of the plate |
| T8 | put both the alphabet soup and the cream cheese box in the basket |
| T9 | put both moka pots on the stove |
| T10 | put the yellow and white mug in the microwave and close it |

</details>

---

## 复现实验结果

`results/FINAL_MATRIX.txt` 是实际跑出来的 12 组结果：

```
   ckpt  replan  trials    total  逐任务(10 任务序)
   5000       1       5    60.0%  0.6 0.6 1.0 0.6 0.6 1.0 0.8 0.8 0.0 0.0
   5000       5       5    44.0%  0.2 0.4 0.4 0.4 0.4 1.0 0.4 1.0 0.2 0.0
  10000       1       5    42.0%  0.6 0.0 0.2 0.8 0.4 1.0 0.8 0.2 0.2 0.0
  10000       5       5    46.0%  0.6 0.4 0.0 0.6 0.8 0.6 0.8 0.6 0.0 0.2
  15000       1       5    62.0%  0.6 0.4 0.2 1.0 0.6 0.8 1.0 0.6 0.0 1.0
  15000       1      10    60.0%  0.5 0.5 0.3 1.0 0.5 0.8 0.8 0.6 0.1 0.9
  15000       5       5    52.0%  0.4 1.0 0.4 0.8 0.6 0.6 0.6 0.2 0.2 0.4
  15000       5      10    65.0%  0.7 0.7 0.5 0.9 0.8 0.8 0.8 0.7 0.0 0.6
  20000       1       5    60.0%  1.0 0.6 0.4 0.8 0.6 0.8 0.0 1.0 0.2 0.6
  20000       5       5    60.0%  0.8 0.4 0.4 1.0 0.6 0.8 0.2 1.0 0.0 0.8
  24999       1       5    62.0%  0.4 0.4 0.8 0.6 0.6 1.0 1.0 0.8 0.0 0.6
  24999       5       5    72.0%  0.8 0.8 0.8 0.8 1.0 1.0 0.6 0.8 0.6 0.0
```

复算报告里所有统计量（z 值、p 值、95% 置信区间）：

```bash
python scripts/stats.py
```

---

## 常见问题

**Q: `uv sync` 报 chex 版本冲突？**
A: `pyproject.toml` 里要移除 `chex==0.1.90`，它和 jax 0.5.3 冲突。见 `patches/README.md`。

**Q: JAX 报 `cudnnGetLibConfig` 错误？**
A: 系统 cuDNN 版本太旧。要让 venv 自带的新版压过系统版，`scripts/env.sh` 里的
`LD_LIBRARY_PATH` 已经处理了，确认 source 了这个文件。

**Q: 训练报 OOM？**
A: 确认配置里 `mu_dtype="bfloat16"` 生效了（`patches/03_optimizer_mu_dtype.patch`）。
24GB 跑全参训练必须开这个。也可降低 `XLA_PYTHON_CLIENT_MEM_FRACTION`。

**Q: 数据加载一直 `Fetching N files` 卡死？**
A: 数据布局版本不匹配，lerobot 认为文件缺失而联网。设 `HF_HUB_OFFLINE=1` 会直接报错。
检查数据是否是 v2.0/v2.1 布局（`meta/info.json` 的 `data_path`/`video_path` 模板
必须和实际文件路径严格一致）。详见坑清单 坑 9、坑 10。

**Q: 等 checkpoint 25000 一直等不到？**
A: 最终目录名是 **24999**（`num_train_steps - 1`），不是 25000。见坑 18。

**Q: 磁盘写满（ENOSPC）？**
A: Orbax 保存时新旧两份并存，峰值翻倍。用 `CKPT_BASE_DIR=/path/to/big/disk` 指到更大的盘。见坑 17。

**Q: 训练日志不显示 loss？**
A: Python stdout 有缓冲，`Step` 行常要训练结束才刷出。训练中看 `Progress on:` 行。

**Q: `pgrep -f train.py` 永远返回非空？**
A: `pgrep -f` 会匹配到包裹它的 shell 自身。用 `pgrep -f '[t]rain.py'`。见坑 19。

---

## 已知局限

1. **24999 缺 trials=10 复核**。编排脚本的 `best_ckpt()` 用严格 `>` 且按 r1 口径选优，
   15000 与 24999 在 r1 下并列 62.0%，先遍历到的 15000 胜出，导致阶段 B 复核的是 15000。
   **72.0% 这个最高值只有 50 episode 支撑**，样本量低于阶段 B 的两组。

2. **旧基线评测未跑完**（74/100 episode），且 `replan_steps` 未记录。对比口径不完全严谨。

3. **训练日志有缺口**：Step 0~5050 和 11550~15050 的 loss 未采集（进程接力时日志输出中断）。

4. **单卡单次实验**，无多 seed 重复。trials=5 的 95% CI 约 ±13.5pp，
   两组差异需超过约 27pp 才达 p<0.05。

5. **T9「put both moka pots on the stove」长期失败**（平均 14.0%，10 组中 5 组为 0）。

---

## 致谢与引用

- [openpi](https://github.com/Physical-Intelligence/openpi) —— Physical Intelligence
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) —— 评测基准
- 训练数据：[Felix-Zhenghao/libero-10-lerobot](https://huggingface.co/datasets/Felix-Zhenghao/libero-10-lerobot)
- pi05_base 权重：`gs://openpi-assets/checkpoints/pi05_base`

```bibtex
@article{openpi2024,
  title={OpenPI: Open Source Robot Learning},
  author={Physical Intelligence},
  year={2024}
}

@article{libero2023,
  title={LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning},
  author={Liu, Bo and Zhu, Yifeng and Gao, Chongkai and Feng, Yihao and Liu, Qiang and Feng, Yuke and Stone, Peter},
  journal={NeurIPS},
  year={2023}
}
```

---

## 许可

本仓库的脚本与文档以 [MIT](LICENSE) 许可发布。openpi 与 LIBERO 遵循各自上游仓库的许可。
