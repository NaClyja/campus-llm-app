# -*- coding: utf-8 -*-
"""一键重跑全部实验与测试（约 3–5 分钟）。

用法: python scripts/reproduce_all.py
每个子步骤用独立进程运行，任一失败即停止并返回非零退出码。
"""
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY = sys.executable

STEPS = [
    ("生成数据 (seed=20260101)", ["scripts/gen_data.py"]),
    ("基线全量训练 (train --all)", ["ml/train.py", "--all"]),
    ("数据审计", ["scripts/audit_data.py"]),
    ("LR 超参搜索", ["scripts/exp_supervised.py"]),
    ("K-Means 搜索", ["scripts/exp_cluster.py"]),
    ("推荐对比与 SocialMF", ["scripts/exp_recommend.py"]),
    ("审核模块评测", ["scripts/eval_audit.py"]),
    ("接口性能基准", ["scripts/benchmark_api.py"]),
    ("选做实验", ["scripts/exp_optional.py"]),
    ("单元测试", ["-m", "pytest", "-q"]),
]


def main():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(ROOT, "ml") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    t_all = time.time()
    for name, args in STEPS:
        t0 = time.time()
        print(f"\n=== {name} ===", flush=True)
        cmd = [PY, "-X", "utf8"] + [a if a.startswith("-") else os.path.join(ROOT, a) if a.endswith(".py") else a for a in args]
        r = subprocess.run(cmd, cwd=ROOT, env=env)
        if r.returncode != 0:
            print(f"[FAIL] {name} (exit {r.returncode})")
            sys.exit(r.returncode)
        print(f"[OK] {name} ({time.time() - t0:.1f}s)")
    print(f"\nAll steps passed in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
