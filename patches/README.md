# patches/ —— 对 openpi 官方仓库的修改

官方 openpi 仓库**不能直接跑本实验**，必须先应用这些修改。
`scripts/00_setup_env.sh` 会自动应用（幂等，已打过会跳过）。

基于 commit `215abfb217dbac7d5f1273282331b9b1866c0479`（2026-08-24）。

---

## 补丁清单

| 文件 | 作用 | 必须？ |
|---|---|---|
| `01_gemma_lora_alpha.patch` | LoRA `alpha` 从 16 改为 32 | 是 |
| `02_pi0_config_compile_mode.patch` | 移除 `pytorch_compile_mode` 字段 | 是 |
| `03_optimizer_mu_dtype.patch` | 给 `AdamW` 加 `mu_dtype` 参数 | 是 |
| `04_inject_configs.py` | 注入两个训练配置（脚本，非 patch） | 是 |

---

## 逐个说明

### 01_gemma_lora_alpha.patch

**改什么**：`src/openpi/models/gemma.py` 里 `gemma_2b_lora` 变体的 LoRA 配置。

```python
# 改前
lora_configs={"attn": lora.LoRAConfig(rank=16, alpha=16.0), "ffn": lora.LoRAConfig(rank=16, alpha=16.0)}
# 改后
lora_configs={"attn": lora.LoRAConfig(rank=16, alpha=32.0), "ffn": lora.LoRAConfig(rank=16, alpha=32.0)}
```

**为什么**：LoRA 的缩放系数是 `alpha / rank`。官方默认 16/16 = 1.0，改成 32/16 = 2.0
后，LoRA 分支对输出的贡献翻倍。LLM 主干在本方案里是唯一走 LoRA 的部分，
放大它的有效学习率有助于在 ViT 全参训练的同时让语言侧跟上。

> ⚠️ **注意**：本报告正文的「实验配置」章节曾把这里写成 "rank 32"，
> 实际是 **rank 16 + alpha 32**。仓库里的配置以 `01_gemma_lora_alpha.patch` 为准。

---

### 02_pi0_config_compile_mode.patch

**改什么**：`src/openpi/models/pi0_config.py` 移除 `pytorch_compile_mode` 字段及其断言。

**为什么**：官方新版加了这个字段（默认 `"max-autotune"`），但当前环境的
flax 0.10.2 / jax 0.5.3 组合下会触发断言失败。本实验走 JAX 路线不用 PyTorch，
直接删掉最省事。

---

### 03_optimizer_mu_dtype.patch

**改什么**：`src/openpi/training/optimizer.py` 的 `AdamW` 配置类增加 `mu_dtype` 字段，
并透传给 `optax.adamw()`。

**为什么**：**这是单卡 24GB 能跑 ViT + action expert 全参训练的关键**。

AdamW 要为每个可训练参数额外存两份状态（一阶矩 mu、二阶矩 nu）。
全参训练下这部分显存非常可观。设 `mu_dtype="bfloat16"` 后状态从 fp32 降到 bf16，
**实测省约 3.6 GB**。

不改这个，24GB 卡上直接 OOM。

代价：二阶矩精度下降。本实验实测训练全程稳定（loss 单调下降、grad_norm 未触裁剪阈值），
未见负面影响。

---

### 04_inject_configs.py

**改什么**：往 `src/openpi/training/config.py` 的 `_CONFIGS` 列表末尾注入两个配置。

**为什么**：官方仓库**没有** pi05 的 LIBERO LoRA 配置，也没有本实验的方案 D 配置。
这两个配置是本实验的核心，必须手工加。

**用法**（`00_setup_env.sh` 会自动调用，也可手动）：

```bash
python patches/04_inject_configs.py \
    /path/to/openpi/src/openpi/training/config.py \
    /path/to/pi05_base/params/     # 可选：权重路径，默认按本实验目录结构
```

注入的两个配置：

#### `pi05_libero_low_mem_finetune`（旧基线 / 对照组）

官方低显存微调配置，**双 LoRA**（LLM + action expert 都走 LoRA），ViT 完全冻结。
20000 步，LIBERO-10 上得到 **17%** 成功率 —— 这是本实验要超越的基线。

#### `pi05_libero_vit_expert_open`（方案 D / 本实验）

核心改动三处：

| 部位 | 旧基线 | 方案 D |
|---|---|---|
| action expert | `gemma_300m_lora`（LoRA） | **`gemma_300m`（全参）** |
| ViT + connector | 冻结 | **全参训练** |
| LLM 主干 | LoRA | LoRA（不变） |
| AdamW 状态精度 | fp32 | **bfloat16** |

`freeze_filter` 是手工构造的，这是全参开放的关键：

```python
freeze_filter=nnx.All(
    nnx_utils.PathRegex(r".*PaliGemma/llm/.*"),      # 命中 LLM 区域
    nnx.Not(nnx_utils.PathRegex(r".*_1.*")),          # 排除 action expert（路径含 _1）
    nnx.Not(nnx_utils.PathRegex(r".*lora.*")),        # 排除 LoRA 参数本身
)
```

三个条件取交集后，只有「LLM 主干里非 LoRA、非 action expert 的参数」被冻结。
于是：
- `PaliGemma/img/...`（SigLIP ViT）→ 全参训练
- `PaliGemma/img/head`（connector）→ 全参训练
- `PaliGemma/llm/..._1/...`（action expert）→ 全参训练
- `PaliGemma/llm/...` 中带 `lora` 的 → 训练
- `PaliGemma/llm/...` 其余 → 冻结

---

## 其他改动（未做成 patch，说明如下）

以下改动是**环境适配**性质，不影响实验逻辑，按需处理：

| 文件 | 改动 | 说明 |
|---|---|---|
| `pyproject.toml` | 移除 `chex==0.1.90` | 与 jax 0.5.3 冲突 |
| `packages/openpi-client/pyproject.toml` | 加 `tree>=0.2.4`；`[dependency-groups]` 改 `[tool.uv]` | 依赖缺失 + 新版 uv 语法 |
| `uv.lock` | 重新生成 | 上面两项的连带结果 |
| `src/openpi/models_pytorch/*` | 若干 PyTorch 侧类型修正 | 本实验走 JAX，**不影响**，可忽略 |
| `src/openpi/policies/{libero,droid}_policy.py` | 微调 | 本实验不涉及 DROID，可忽略 |

如果 `uv sync` 报错，优先检查 `pyproject.toml` 的 `chex` 冲突。

---

## 验证补丁是否生效

```bash
cd /path/to/openpi

# 1. LoRA alpha
grep -n 'alpha=32.0' src/openpi/models/gemma.py
# 应看到 gemma_2b_lora 变体里 alpha=32.0

# 2. mu_dtype
grep -n 'mu_dtype' src/openpi/training/optimizer.py
# 应看到 2 处：字段声明 + optax.adamw 调用

# 3. 两个配置
grep -n 'pi05_libero_vit_expert_open\|pi05_libero_low_mem_finetune' \
    src/openpi/training/config.py
# 应看到各 1 处 name= 定义

# 4. 配置能被解析
.venv/bin/python -c "
from openpi.training import config as c
cfg = c.get_config('pi05_libero_vit_expert_open')
print('batch_size      :', cfg.batch_size)
print('num_train_steps :', cfg.num_train_steps)
print('optimizer       :', cfg.optimizer)
print('freeze_filter   :', cfg.freeze_filter)
"
```

期望输出里 `optimizer` 应含 `mu_dtype='bfloat16'`。

---

## 一键检查脚本

```bash
bash patches/verify_patches.sh /path/to/openpi
```
