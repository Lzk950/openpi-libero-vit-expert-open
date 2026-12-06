"""本实验的统计分析脚本 —— 比例检验 z 值 / p 值 / 95% 置信区间。

用法：
    python scripts/stats.py

所有数字来自 results/FINAL_MATRIX.txt（服务器实际跑出的结果），
不是编造的。改动数据请同步改这里。

统计方法说明（给非统计背景的读者）：
- 两独立样本比例检验（pooled variance z-test），双侧
- 零假设 H0：两组的真实成功率相同
- p 值 < 0.05 通常认为差异"统计显著"（不太可能是随机波动造成的）
- z 值绝对值越大，差异越不可能是随机波动
- 95% CI：真实成功率有 95% 的把握落在这个区间里
"""
import math


def ztest(x1, n1, x2, n2, label=""):
    """两独立样本比例检验（合并方差 z 检验，双侧）。"""
    p1, p2 = x1 / n1, x2 / n2
    p = (x1 + x2) / (n1 + n2)                      # 合并比例
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))  # 标准误
    z = (p1 - p2) / se if se > 0 else float("nan")
    # 双侧 p 值（正态分布）
    pval = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    sig = "显著" if pval < 0.05 else "不显著"
    print(f"{label}")
    print(f"    {x1}/{n1}={p1*100:.1f}%  vs  {x2}/{n2}={p2*100:.1f}%")
    print(f"    差异 {(p1-p2)*100:+.1f}pp   z={z:.3f}   p={pval:.4f}   [{sig}]")
    return z, pval


def ci(x, n):
    """95% 置信区间（正态近似）。"""
    p = x / n
    se = math.sqrt(p * (1 - p) / n)
    return p, 1.96 * se


# ============================================================================
# 实验数据（来自 results/FINAL_MATRIX.txt）
# ============================================================================
# 阶段 A：trials=5，每个 ckpt 50 episode
#   ckpt -> ((r1 成功数, 50), (r5 成功数, 50))
DATA_T5 = {
    5000:  ((30, 50), (22, 50)),
    10000: ((21, 50), (23, 50)),
    15000: ((31, 50), (26, 50)),
    20000: ((30, 50), (30, 50)),
    24999: ((31, 50), (36, 50)),
}

# 阶段 B：trials=10，ckpt 15000，100 episode
T10_15000 = ((60, 100), (65, 100))

# 旧 LoRA 基线（评测未跑完，74/100 episode，13 次成功）
BASELINE = (13, 74)

# 逐任务成功率（阶段 A，trials=5，10 组平均）
TASKS = [
    "T1  put both the alphabet soup and the tomato sauce in the basket",
    "T2  put both the cream cheese box and the butter in the basket",
    "T3  turn on the stove and put the moka pot on it",
    "T4  put the black bowl in the bottom drawer of the cabinet and close it",
    "T5  put the white mug on the left plate and put the yellow and white mug on the right plate",
    "T6  pick up the book and place it in the back compartment of the caddy",
    "T7  put the white mug on the plate and put the chocolate pudding to the right of the plate",
    "T8  put both the alphabet soup and the cream cheese box in the basket",
    "T9  put both moka pots on the stove",
    "T10 put the yellow and white mug in the microwave and close it",
]
PERTASK_R1 = {
    5000:  [0.6, 0.6, 1.0, 0.6, 0.6, 1.0, 0.8, 0.8, 0.0, 0.0],
    10000: [0.6, 0.0, 0.2, 0.8, 0.4, 1.0, 0.8, 0.2, 0.2, 0.0],
    15000: [0.6, 0.4, 0.2, 1.0, 0.6, 0.8, 1.0, 0.6, 0.0, 1.0],
    20000: [1.0, 0.6, 0.4, 0.8, 0.6, 0.8, 0.0, 1.0, 0.2, 0.6],
    24999: [0.4, 0.4, 0.8, 0.6, 0.6, 1.0, 1.0, 0.8, 0.0, 0.6],
}
PERTASK_R5 = {
    5000:  [0.2, 0.4, 0.4, 0.4, 0.4, 1.0, 0.4, 1.0, 0.2, 0.0],
    10000: [0.6, 0.4, 0.0, 0.6, 0.8, 0.6, 0.8, 0.6, 0.0, 0.2],
    15000: [0.4, 1.0, 0.4, 0.8, 0.6, 0.6, 0.6, 0.2, 0.2, 0.4],
    20000: [0.8, 0.4, 0.4, 1.0, 0.6, 0.8, 0.2, 1.0, 0.0, 0.8],
    24999: [0.8, 0.8, 0.8, 0.8, 1.0, 1.0, 0.6, 0.8, 0.6, 0.0],
}

# ============================================================================
print("=" * 74)
print(" 1. replan_steps 是否为瓶颈：逐 ckpt 对比 r1 vs r5（trials=5）")
print("=" * 74)
for k, (a, b) in DATA_T5.items():
    ztest(a[0], a[1], b[0], b[1], f"  ckpt {k}")

print()
print("=" * 74)
print(" 2. replan_steps 池化对比（5 ckpt × 50 ep = 250 ep，统计功效最高）")
print("=" * 74)
r1s = sum(v[0][0] for v in DATA_T5.values())
r5s = sum(v[1][0] for v in DATA_T5.values())
ztest(r1s, 250, r5s, 250, "  池化 r1 vs r5")
print(f"\n    池化成功率: r1 = {r1s}/250 = {r1s/250*100:.1f}%")
print(f"                r5 = {r5s}/250 = {r5s/250*100:.1f}%")

print()
print("=" * 74)
print(" 3. 阶段 B 复核（trials=10，ckpt 15000，100 ep）")
print("=" * 74)
ztest(T10_15000[0][0], T10_15000[0][1], T10_15000[1][0], T10_15000[1][1],
      "  s15000 t10 r1 vs r5")

print()
print("=" * 74)
print(" 4. 新配置 vs 旧 LoRA 基线（13/74 = 17.6%）")
print("=" * 74)
ztest(60, 100, BASELINE[0], BASELINE[1], "  s15000_r1_t10 vs 基线")
ztest(65, 100, BASELINE[0], BASELINE[1], "  s15000_r5_t10 vs 基线")
ztest(36, 50, BASELINE[0], BASELINE[1], "  s24999_r5(t5) vs 基线")
print(f"\n    提升倍数（按基线 17% 计）:")
print(f"      60% / 17% = {60/17:.2f}x")
print(f"      65% / 17% = {65/17:.2f}x")
print(f"      72% / 17% = {72/17:.2f}x")

print()
print("=" * 74)
print(" 5. 95% 置信区间")
print("=" * 74)
print(f"  {'评测组':<18}{'成功/总数':>10}{'成功率':>9}{'95% CI':>22}")
groups = []
for k, (a, b) in DATA_T5.items():
    groups.append((f"s{k}_r1", a))
    groups.append((f"s{k}_r5", b))
groups.append(("s15000_r1_t10", T10_15000[0]))
groups.append(("s15000_r5_t10", T10_15000[1]))
for lbl, (x, n) in groups:
    p, h = ci(x, n)
    lo, hi = max(0.0, p - h), min(1.0, p + h)
    print(f"  {lbl:<18}{f'{x}/{n}':>10}{p*100:>8.1f}%{f'[{lo*100:.1f}%, {hi*100:.1f}%]':>22}")

print()
print("    说明：trials=5 的 CI 宽度约 ±13.5pp，trials=10 收窄至约 ±9.5pp。")
print("          trials=5 下两组差异需超过约 27pp 才达 p<0.05。")

print()
print("=" * 74)
print(" 6. 逐任务分析（阶段 A，5 ckpt × 2 replan = 10 组）")
print("=" * 74)
print(f"  {'任务':<6}{'r1均值':>9}{'r5均值':>9}{'总均值':>9}{'最低':>7}{'最高':>7}  描述")
rows = []
for i, t in enumerate(TASKS):
    a = [PERTASK_R1[k][i] for k in PERTASK_R1]
    b = [PERTASK_R5[k][i] for k in PERTASK_R5]
    allv = a + b
    rows.append((i, sum(a) / 5, sum(b) / 5, sum(allv) / 10, min(allv), max(allv), t))
for i, r1a, r5a, alla, mn, mx, t in sorted(rows, key=lambda r: -r[3]):
    print(f"  T{i+1:<5}{r1a*100:>8.1f}%{r5a*100:>8.1f}%{alla*100:>8.1f}%{mn*100:>6.0f}%{mx*100:>6.0f}%  {t[:52]}")

print()
print("    难度分层：")
for i, r1a, r5a, alla, mn, mx, t in sorted(rows, key=lambda r: -r[3]):
    if alla >= 0.70:
        tier = "稳定高分"
    elif alla >= 0.50:
        tier = "中等"
    elif alla >= 0.30:
        tier = "偏难" + ("（波动大）" if mx - mn >= 0.8 else "")
    else:
        tier = "长期失败" if mx <= 0.6 else "难（波动极大）"
    print(f"      T{i+1:<3} {alla*100:>5.1f}%  {tier}")

print()
print("=" * 74)
print(" 7. 成功率随训练步数的趋势")
print("=" * 74)
print(f"  {'ckpt':>8}{'r1':>9}{'r5':>9}{'平均':>9}")
for k in sorted(DATA_T5):
    a, b = DATA_T5[k]
    p1, p5 = a[0] / a[1], b[0] / b[1]
    print(f"  {k:>8}{p1*100:>8.1f}%{p5*100:>8.1f}%{(p1+p5)/2*100:>8.1f}%")

r5_seq = [DATA_T5[k][1][0] / 50 * 100 for k in sorted(DATA_T5)]
mono = all(r5_seq[i] < r5_seq[i + 1] for i in range(len(r5_seq) - 1))
print(f"\n    r5 口径: {' → '.join(f'{v:.0f}%' for v in r5_seq)}")
print(f"    单调递增: {'是' if mono else '否'}")
print(f"    最后一段增幅: {r5_seq[-1]-r5_seq[-2]:+.0f}pp（全程最大 → 无平台期）")

print()
print("=" * 74)
print(" 结论摘要")
print("=" * 74)
print("  1. replan_steps 不是瓶颈：池化 p=0.589，t10 复核 p=0.465，方向不一致")
print("  2. r5 口径成功率单调上升，无平台期、无过拟合")
print("  3. 相比旧基线 17% 提升 3.53~4.24 倍，p < 0.0001")
print("  4. 最优 ckpt = 24999 + replan=5 = 72.0%（但缺 trials=10 复核）")
print("  5. 最大短板 T9「两个摩卡壶→炉灶」平均仅 14.0%")
print("  6. r5 评测快约 2.5 倍，部署推荐 replan_steps=5")
