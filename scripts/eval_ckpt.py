"""评测单个 checkpoint，支持对比不同 replan_steps。

用法（在服务器上）:
    python eval_ckpt.py --step 5000 --replan 1 --trials 10 --tag r1
    python eval_ckpt.py --step 5000 --replan 5 --trials 10 --tag r5

前置: 训练已停止（GPU 显存需要约 8GB，训练占用 23.8GB 时无法并行）。
"""
import argparse
import glob
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = "/root/gpufree-data/openpi_libero"
PROJ = ROOT + "/openpi"
PY = PROJ + "/.venv/bin/python"
RES = ROOT + "/results"
CONFIG = "pi05_libero_vit_expert_open"
EXP = "vit_open_25k"
CKPT_BASE = f"{PROJ}/checkpoints/{CONFIG}/{EXP}"
ENV = (
    f"source {ROOT}/my_env.sh && cd {PROJ} && "
    f"export PATH={PROJ}/.venv/bin:$PATH && "
    f"export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 && "
)


def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open("/tmp/eval_ckpt_run.log", "a") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    tag = args.tag or f"s{args.step}_r{args.replan}"
    ckpt = f"{CKPT_BASE}/{args.step}"
    vdir = f"{RES}/eval_videos_{tag}"
    slog = f"{RES}/eval_server_{tag}.log"
    clog = f"{RES}/eval_client_{tag}.log"

    if not os.path.isdir(ckpt):
        log(f"checkpoint 不存在: {ckpt}")
        sys.exit(1)

    os.makedirs(vdir, exist_ok=True)
    log(f"=== 评测 step={args.step} replan={args.replan} trials={args.trials} tag={tag} ===")

    # 1) 启动 policy server
    srv = (
        f"CUDA_VISIBLE_DEVICES=0 {PY} {PROJ}/scripts/serve_policy.py "
        f"--port {args.port} policy:checkpoint "
        f"--policy.config {CONFIG} --policy.dir {ckpt}"
    )
    full = ENV + (
        f'setsid bash -c "{srv} > {slog} 2>&1; echo SERVER_RC=$? >> {slog}" '
        f"< /dev/null > /dev/null 2>&1 &"
    )
    subprocess.run(["bash", "-c", full], cwd=PROJ)

    ready = False
    for _ in range(120):
        time.sleep(5)
        if not os.path.exists(slog):
            continue
        lg = open(slog, errors="replace").read()
        if "listening on" in lg or "server listening" in lg:
            ready = True
            break
        if "SERVER_RC=" in lg:
            log("Server 启动失败:\n" + lg[-1500:])
            sys.exit(1)
    log(f"server ready={ready}")
    if not ready:
        log("Server 未就绪，中止")
        sys.exit(1)

    # 2) 跑评测 client
    cmd = (
        f"{PY} {PROJ}/examples/libero/main.py "
        f"--args.task-suite-name libero_10 "
        f"--args.num-trials-per-task {args.trials} "
        f"--args.replan-steps {args.replan} "
        f"--args.video-out-path {vdir} "
        f"--args.host 0.0.0.0 --args.port {args.port}"
    )
    full = ENV + (
        f'setsid bash -c "{cmd} > {clog} 2>&1; echo EVAL_RC=$? >> {clog}" '
        f"< /dev/null > /dev/null 2>&1 &"
    )
    subprocess.run(["bash", "-c", full], cwd=PROJ)

    # 3) 等待完成
    last = ""
    while True:
        time.sleep(60)
        lg = open(clog, errors="replace").read() if os.path.exists(clog) else ""
        nv = len(glob.glob(vdir + "/*.mp4"))
        ns = len(glob.glob(vdir + "/*success.mp4"))
        total = 10 * args.trials
        msg = f"视频 {nv}/{total} (成功 {ns})"
        if msg != last:
            log(msg)
            last = msg
        if "EVAL_RC=" in lg:
            log("评测结束")
            break

    # 4) 汇总
    lg = open(clog, errors="replace").read()
    shutil.copy2(clog, f"{RES}/eval_final_{tag}.log")
    ns = len(glob.glob(vdir + "/*success.mp4"))
    nv = len(glob.glob(vdir + "/*.mp4"))
    with open(f"{RES}/EVAL_{tag}.txt", "w") as f:
        f.write(f"=== LIBERO-10 评测 ===\n")
        f.write(f"checkpoint: {CONFIG}/{EXP}/{args.step}\n")
        f.write(f"replan_steps: {args.replan}\n")
        f.write(f"trials_per_task: {args.trials}\n")
        f.write(f"完成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"视频总数: {nv}\n")
        f.write(f"成功视频: {ns}\n")
        if nv:
            f.write(f"成功率(按视频): {ns / nv * 100:.1f}%\n\n")
        lines = [x for x in lg.splitlines()
                 if "success rate" in x.lower() or "# successes" in x or "# episodes" in x]
        f.write("\n".join(lines[-30:]) + "\n")
    log(f"结果: 成功 {ns}/{nv} = {ns / nv * 100:.1f}%  ->  {RES}/EVAL_{tag}.txt")

    # 5) 关掉 server 释放显存
    subprocess.run(["bash", "-c", f"pkill -f 'serve_policy.py --port {args.port}'"],
                   capture_output=True)
    log("server 已关闭")


if __name__ == "__main__":
    main()
