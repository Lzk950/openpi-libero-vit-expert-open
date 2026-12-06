"""方案 D：收官编排 —— 等 25k 训练自然完成 -> 补齐 5x2 评测矩阵 -> 最佳 ckpt 统计复核。

设计要点:
- 训练当前 18.3k/25k，25k ckpt 预计 02:43 落盘，之后 train.py 因 num_train_steps=25000
  会自然退出。因此**全程不打断训练**，等它自己跑完再评测，实现零进度损失，
  也避免反复 SIGTERM/restore 带来的风险。
- 阶段 A 补齐 5 个 ckpt x 2 种 replan_steps 的完整矩阵（trials=5，与已有
  s5000_r5 / s5000_r1 / s10000_r1 完全同口径，可直接对比）。
  已有 EVAL_*.txt 的组合自动跳过，不重复烧 GPU。
- 阶段 B 自动挑出 r1 成功率最高的 ckpt，用 trials=10（100 episode）复评 r1 与 r5，
  把 SE 从 ±7pp 降到 ±5pp，解决当前 p≈0.11 的统计功效不足问题。
- 每组评测前强制 pkill serve_policy.py + 等显存释放；单组失败自动重试 1 次。
- 全部结果汇总写入 results/FINAL_MATRIX.txt，供后续生成实验报告。
"""
import os
import re
import subprocess
import sys
import time

ROOT = "/root/gpufree-data/openpi_libero"
PROJ = ROOT + "/openpi"
PY = PROJ + "/.venv/bin/python"
CKPT = f"{PROJ}/checkpoints/pi05_libero_vit_expert_open/vit_open_25k"
RES = ROOT + "/results"
LOGF = "/tmp/orch_d.log"
FINAL_STEP = 24999

# 阶段 A：补齐矩阵。顺序按"结论重要度"排，先出关键结论，r5 放后面。
PHASE_A = [
    (24999, 1),
    (20000, 1),
    (15000, 1),
    (10000, 5),
    (20000, 5),
    (24999, 5),
    (15000, 5),
]
TRIALS_A = 5
TRIALS_B = 10

# 单组评测耗时经验值（分钟），仅用于打印 ETA
ETA_MIN = {(1, 5): 41, (5, 5): 17, (1, 10): 82, (5, 10): 34}


def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOGF, "a") as f:
        f.write(line + "\n")


def sh(cmd, timeout=120):
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def ckpt_ready(step):
    d = f"{CKPT}/{step}"
    if not os.path.exists(f"{d}/_CHECKPOINT_METADATA"):
        return False
    if not os.path.isdir(f"{d}/params") or not os.path.isdir(f"{d}/train_state"):
        return False

    def size():
        rc, out, _ = sh(f"du -sb {d} 2>/dev/null | cut -f1")
        try:
            return int(out)
        except ValueError:
            return -1

    s1 = size()
    time.sleep(20)
    s2 = size()
    if s1 <= 0 or s2 <= 0 or s1 != s2:
        return False
    if s2 < 8 * 1024 ** 3:
        return False
    return True


def wait_for_ckpt(step, max_wait=5 * 3600):
    log(f"等待 checkpoint {step} 落盘（训练自然完成，不打断）...")
    t0 = time.time()
    while time.time() - t0 < max_wait:
        if ckpt_ready(step):
            rc, out, _ = sh(f"du -sh {CKPT}/{step} | cut -f1")
            log(f"checkpoint {step} 就绪 ({out})")
            return True
        time.sleep(60)
    log(f"等待超时（{max_wait}s），中止")
    return False


def train_pid():
    # 注意：不能用 pgrep -f —— 调用本函数的 bash -c 进程 cmdline 本身就含
    # 'train.py pi05_libero_vit_expert_open'，pgrep -f 会匹配到它自己，导致
    # wait_train_exit() 永远等不到退出。故只认 comm 为 python 的真实训练进程。
    rc, out, _ = sh(
        "ps -eo pid,comm,args --no-headers "
        "| awk '$2 ~ /^python/ && /scripts\/train\\.py pi05_libero_vit_expert_open/ {print $1}' "
        "| head -1"
    )
    return out.strip()


def wait_train_exit(max_wait=25 * 60):
    pid = train_pid()
    if not pid:
        log("训练进程已自然退出")
        return True
    log(f"25k 已落盘，等待训练进程 PID {pid} 自然退出（最多 {max_wait // 60} 分钟）...")
    t0 = time.time()
    while time.time() - t0 < max_wait:
        if not train_pid():
            log("训练进程已退出")
            return True
        time.sleep(30)
    pid = train_pid()
    if not pid:
        return True
    log(f"训练进程 {pid} 仍存活（25k ckpt 已完整落盘），SIGTERM 收尾")
    sh(f"kill -TERM {pid}")
    for _ in range(36):
        time.sleep(5)
        if not train_pid():
            log("训练进程已退出")
            return True
    pid = train_pid()
    if pid:
        log("SIGTERM 无效，改用 SIGKILL（25k ckpt 已落盘，安全）")
        sh(f"kill -KILL {pid}")
        time.sleep(15)
    return not train_pid()


def gpu_used():
    rc, out, _ = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
    try:
        return int(out.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 99999


def wait_gpu_free(max_wait=900):
    sh("pkill -f 'serve_policy.py' || true")
    time.sleep(8)
    t0 = time.time()
    used = 99999
    while time.time() - t0 < max_wait:
        used = gpu_used()
        if used < 2000:
            return True
        time.sleep(10)
    log(f"显存未完全释放（used={used} MiB），继续尝试评测")
    return False


def parse_total(tag):
    """从 EVAL_{tag}.txt 取 Total success rate（唯一可信口径）。"""
    f = f"{RES}/EVAL_{tag}.txt"
    if not os.path.exists(f):
        return None
    try:
        txt = open(f, encoding="utf-8", errors="replace").read()
    except OSError:
        return None
    m = re.findall(r"Total success rate:\s*([0-9.]+)", txt)
    if not m:
        return None
    return float(m[-1])


def parse_per_task(tag):
    """从 eval_final_{tag}.log 取 10 个任务的逐任务成功率（顺序即 LIBERO-10 任务序）。"""
    f = f"{RES}/eval_final_{tag}.log"
    if not os.path.exists(f):
        return []
    try:
        txt = open(f, encoding="utf-8", errors="replace").read()
    except OSError:
        return []
    return [float(x) for x in re.findall(r"Current task success rate:\s*([0-9.]+)", txt)]


def eval_done(tag):
    return parse_total(tag) is not None


def run_eval(step, replan, trials, tag):
    log(f"=== 评测 step={step} replan={replan} tag={tag} trials={trials} ===")
    t0 = time.time()
    rc, out, err = sh(
        f"{PY} {ROOT}/scripts/eval_ckpt.py --step {step} --replan {replan} "
        f"--trials {trials} --tag {tag}",
        timeout=6 * 3600,
    )
    dur = (time.time() - t0) / 60
    log(f"评测 {tag} rc={rc}，耗时 {dur:.1f} 分钟")
    if rc != 0:
        log("stderr 尾部: " + err[-800:])
    tot = parse_total(tag)
    if tot is None:
        log(f"!! {tag} 未解析到 Total success rate，需人工检查")
    else:
        log(f"{tag} Total success rate = {tot:.2f}（{round(tot * 10 * trials)}/{10 * trials}）")
    per = parse_per_task(tag)
    if per:
        log(f"{tag} 逐任务: " + " ".join(f"{x:.1f}" for x in per))
    sh("pkill -f 'serve_policy.py' || true")
    time.sleep(10)
    return rc, tot


def eval_with_retry(step, replan, trials, tag):
    for attempt in (1, 2):
        wait_gpu_free()
        rc, tot = run_eval(step, replan, trials, tag)
        if rc == 0 and tot is not None:
            return rc, tot
        log(f"{tag} 第 {attempt} 次未成功" + ("，重试" if attempt == 1 else "，放弃"))
    return rc, None


def collect_matrix():
    """汇总所有已完成的 EVAL_* 结果，返回 [(step, replan, trials, total, per_task)]。"""
    rows = []
    for step in (5000, 10000, 15000, 20000, 24999):
        for replan in (1, 5):
            for trials, sfx in ((5, ""), (10, "_t10")):
                tag = f"s{step}_r{replan}{sfx}"
                tot = parse_total(tag)
                if tot is None:
                    continue
                rows.append((step, replan, trials, tot, parse_per_task(tag)))
    return rows


def write_matrix():
    rows = collect_matrix()
    lines = ["=== LIBERO-10 评测汇总矩阵 ===",
             f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
             f"{'ckpt':>7} {'replan':>7} {'trials':>7} {'total':>8}  逐任务(10 任务序)"]
    for step, replan, trials, tot, per in rows:
        per_s = " ".join(f"{x:.1f}" for x in per) if per else "(未提取)"
        lines.append(f"{step:>7} {replan:>7} {trials:>7} {tot * 100:>7.1f}%  {per_s}")
    lines.append("")
    lines.append("口径说明: total 取 EVAL_*.txt 的 `Total success rate`；")
    lines.append("          EVAL_*.txt 中的「成功率(按视频)」因视频数远少于 episode 数，不可信。")
    txt = "\n".join(lines) + "\n"
    with open(f"{RES}/FINAL_MATRIX.txt", "w", encoding="utf-8") as f:
        f.write(txt)
    log("已写入 results/FINAL_MATRIX.txt:\n" + txt)
    return rows


def best_ckpt():
    """在 trials=5 的 r1 结果里挑成功率最高的 ckpt。"""
    best, best_v = None, -1.0
    for step in (5000, 10000, 15000, 20000, 24999):
        v = parse_total(f"s{step}_r1")
        if v is not None and v > best_v:
            best, best_v = step, v
    return best, best_v


def eta_str(mins):
    return time.strftime("%H:%M", time.localtime(time.time() + mins * 60))


def main():
    log("=== 方案 D 收官编排启动：补齐 5x2 评测矩阵 + 最佳 ckpt 统计复核 ===")

    if not wait_for_ckpt(FINAL_STEP):
        log("未等到 25k ckpt，不动训练，直接退出")
        sys.exit(1)

    wait_train_exit()
    wait_gpu_free()

    # ---------- 阶段 A：补齐矩阵 ----------
    todo = [(s, r) for s, r in PHASE_A if not eval_done(f"s{s}_r{r}")]
    log(f"阶段 A 待评测 {len(todo)} 组: " + ", ".join(f"s{s}_r{r}" for s, r in todo))
    log(f"阶段 A 预计结束 {eta_str(sum(ETA_MIN[(r, TRIALS_A)] for _, r in todo))}")

    rcs = {}
    for i, (step, replan) in enumerate(todo, 1):
        tag = f"s{step}_r{replan}"
        rest = sum(ETA_MIN[(r, TRIALS_A)] for _, r in todo[i - 1:])
        log(f"--- 阶段 A [{i}/{len(todo)}] {tag}，剩余约 {rest} 分钟（预计 {eta_str(rest)}）---")
        rc, tot = eval_with_retry(step, replan, TRIALS_A, tag)
        rcs[tag] = rc
        write_matrix()

    # ---------- 阶段 B：最佳 ckpt 统计复核 ----------
    bstep, bval = best_ckpt()
    if bstep is None:
        log("!! 无任何 r1 结果，跳过阶段 B")
    else:
        log(f"=== 阶段 B：最佳 ckpt = {bstep}（r1={bval * 100:.1f}%），trials={TRIALS_B} 复核 ===")
        todo_b = [(bstep, 1), (bstep, 5)]
        todo_b = [(s, r) for s, r in todo_b if not eval_done(f"s{s}_r{r}_t10")]
        log(f"阶段 B 待评测 {len(todo_b)} 组: " + ", ".join(f"s{s}_r{r}_t10" for s, r in todo_b))
        log(f"阶段 B 预计结束 {eta_str(sum(ETA_MIN[(r, TRIALS_B)] for _, r in todo_b))}")
        for i, (step, replan) in enumerate(todo_b, 1):
            tag = f"s{step}_r{replan}_t10"
            rest = sum(ETA_MIN[(r, TRIALS_B)] for _, r in todo_b[i - 1:])
            log(f"--- 阶段 B [{i}/{len(todo_b)}] {tag}，剩余约 {rest} 分钟（预计 {eta_str(rest)}）---")
            rc, tot = eval_with_retry(step, replan, TRIALS_B, tag)
            rcs[tag] = rc
            write_matrix()

    rows = write_matrix()
    log("=== 编排完成 ===")
    log(f"评测返回码: {rcs}")
    log(f"共 {len(rows)} 组结果已汇总至 {RES}/FINAL_MATRIX.txt")


if __name__ == "__main__":
    main()
