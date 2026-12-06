# actual_run —— 本实验实际执行过的脚本（存档，勿直接复用）

这个目录放的是**本次实验真实跑过的脚本原件**，留作证据链，不是复现入口。

复现请用上一级的 `00_setup_env.sh` → `01_prepare_data.sh` → `02_train.sh` → `03_orchestrate_eval.sh`，
那四个是整理过、幂等、带预检和回查的版本。

| 文件 | 说明 |
|---|---|
| `orchestrate_d.py` | 本次收官编排的原始脚本（含阶段 A 补矩阵 + 阶段 B trials=10 复核）。路径硬编码为 `/root/gpufree-data/openpi_libero` |
| `resume_vit25k.sh` | 从 checkpoint 续训并把 `keep_period` 改成 5000 的原始命令 |

## 为什么存档而不直接用

这两个脚本带着本次实验的现场约束，换机器跑不通，而且有已知缺陷：

1. **`orchestrate_d.py` 的 `best_ckpt()` 用严格 `>` 且按 r1 口径选优**。
   15000 与 24999 在 r1 下并列 62.0%，先遍历到的 15000 胜出，
   导致阶段 B 复核的是 15000 而非全场最高的 24999（72.0%）。
   详见 `docs/实验报告.md` 的「问题 3」。

2. **路径全硬编码**，且依赖 `setsid`、具体 venv 位置等现场环境。

3. **`resume_vit25k.sh` 里的 `keep_period=5000`** 是本次实验为保住 5k/10k/15k/20k/25k
   五个拐点特意改的（原默认 10000 只会留 10k/20k）。整理后的 `02_train.sh`
   已把 `keep_period` 默认设成与 `save_interval` 相同。

如果你的目的是「照着做一遍同样的实验」，看 `02_train.sh` 和 `03_orchestrate_eval.sh` 就够。
看这里的原件是想了解报告里提到的问题具体长什么样。
