# -*- coding: utf-8 -*-
"""逻辑回归超参数验证实验：网格搜索 + 随机搜索 + 5 折分层交叉验证 + 收敛曲线。

用法: python scripts/exp_supervised.py [--fast]
输出: reports/tuning/lr_grid_folds.csv
      reports/tuning/lr_grid_summary.csv
      reports/tuning/lr_random.csv
      reports/tuning/lr_convergence.csv
      reports/tuning/lr_eval_curve.csv
      reports/tuning/fig_lr_convergence.png
      reports/tuning/lr_selected.json
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ml"))
import data as D  # noqa: E402
import supervised as SV  # noqa: E402

OUT = os.path.join(ROOT, "reports", "tuning")
EPOCHS = 400


def macro_f1(y, p):
    f1s = []
    for c in set(y):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


def stratified_folds(y, n_splits=5, seed=42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]
    for c in np.unique(y):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        for k, i in enumerate(idx):
            folds[k % n_splits].append(int(i))
    return [np.array(sorted(f)) for f in folds]


def cv_eval(X, y, folds, lr, l2, epochs=EPOCHS, keep_history=False):
    accs, f1s, losses, secs = [], [], [], []
    hist_acc = []
    for f in range(len(folds)):
        te = folds[f]
        tr = np.setdiff1d(np.arange(len(y)), te)
        t0 = time.time()
        m = SV.LogisticRegression(lr=lr, epochs=epochs, l2=l2)
        m.fit(X[tr], y[tr], X[te], y[te])
        p = m.predict(X[te])
        accs.append(float((p == y[te]).mean()))
        f1s.append(macro_f1(y[te], p))
        losses.append(float(m.history_[-1]["train_loss"]))
        secs.append(time.time() - t0)
        hist_acc.append(m.history_)
    out = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
           "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
           "train_loss_mean": float(np.mean(losses)), "sec_mean": float(np.mean(secs)),
           "fold_acc": accs, "fold_f1": f1s}
    if keep_history:
        out["history"] = hist_acc
    return out


def _write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="减少网格密度用于快速冒烟")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    d = D.load_all(os.path.join(ROOT, "data"))
    texts = d["texts"]
    X, y, vocab, labels = D.build_text_matrix(texts, use_bigram=True)
    X_uni, y_uni, vocab_uni, _ = D.build_text_matrix(texts, use_bigram=False)
    folds = stratified_folds(y, 5, seed=42)

    lrs = [0.25, 0.5, 1.0, 2.0]
    l2s = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
    if a.fast:
        lrs, l2s = [0.5], [0.001, 0.01, 0.1]
    grid_rows, fold_rows = [], []
    for lr, l2 in itertools.product(lrs, l2s):
        r = cv_eval(X, y, folds, lr, l2)
        grid_rows.append({"lr": lr, "l2": l2, "epochs": EPOCHS,
                          "acc_mean": round(r["acc_mean"], 4), "acc_std": round(r["acc_std"], 4),
                          "f1_mean": round(r["f1_mean"], 4), "f1_std": round(r["f1_std"], 4),
                          "train_loss_mean": round(r["train_loss_mean"], 4),
                          "sec_mean": round(r["sec_mean"], 2)})
        for k, (fa, ff) in enumerate(zip(r["fold_acc"], r["fold_f1"])):
            fold_rows.append({"lr": lr, "l2": l2, "fold": k, "acc": round(fa, 4),
                              "macro_f1": round(ff, 4)})
    _write_csv(os.path.join(OUT, "lr_grid_folds.csv"), fold_rows)
    _write_csv(os.path.join(OUT, "lr_grid_summary.csv"), grid_rows)
    print(f"grid done: {len(grid_rows)} configs x 5 folds")

    # ---------- 随机搜索 ----------
    rng = np.random.default_rng(2026)
    rand_rows = []
    n_trials = 8 if a.fast else 24
    for t in range(n_trials):
        lr = float(np.round(10 ** rng.uniform(np.log10(0.2), np.log10(3.0)), 3))
        l2 = float(np.round(10 ** rng.uniform(np.log10(1e-4), np.log10(0.5)), 5))
        ep = int(rng.choice([200, 300, 400]))
        r = cv_eval(X, y, folds, lr, l2, epochs=ep)
        rand_rows.append({"trial": t + 1, "lr": lr, "l2": l2, "epochs": ep,
                          "acc_mean": round(r["acc_mean"], 4), "acc_std": round(r["acc_std"], 4),
                          "f1_mean": round(r["f1_mean"], 4), "f1_std": round(r["f1_std"], 4),
                          "train_loss_mean": round(r["train_loss_mean"], 4),
                          "sec_mean": round(r["sec_mean"], 2)})
    _write_csv(os.path.join(OUT, "lr_random.csv"), rand_rows)

    # ---------- 收敛曲线：固定 lr=0.5，对比不同 l2 ----------
    curve_l2s = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
    if a.fast:
        curve_l2s = [0.001, 0.01, 0.1]
    conv_rows = []
    for l2 in curve_l2s:
        r = cv_eval(X, y, folds, 0.5, l2, keep_history=True)
        hs = r["history"]
        for ep in range(EPOCHS):
            conv_rows.append({
                "l2": l2, "epoch": ep + 1,
                "train_loss": round(float(np.mean([h[ep]["train_loss"] for h in hs])), 5),
                "val_loss": round(float(np.mean([h[ep]["val_loss"] for h in hs])), 5),
                "train_acc": round(float(np.mean([h[ep]["train_acc"] for h in hs])), 5),
                "val_acc": round(float(np.mean([h[ep]["val_acc"] for h in hs])), 5),
            })
    _write_csv(os.path.join(OUT, "lr_convergence.csv"), conv_rows)

    # ---------- 最终配置选择：1-SE 规则 ----------
    grid_rows.sort(key=lambda r: (-r["f1_mean"], r["l2"], r["lr"]))
    best = grid_rows[0]
    # 用 5 折 std / sqrt(5) 作为均值标准误
    se = best["f1_std"] / np.sqrt(5)
    thresh = best["f1_mean"] - se
    candidates = [r for r in grid_rows if r["f1_mean"] >= thresh]
    # 在 1-SE 内选更简单的模型：更强正则(更大 l2)、更小 lr、更小 epoch
    chosen = sorted(candidates, key=lambda r: (-r["l2"], r["lr"]))[0]
    # unigram 基线（同 CV、同最优网格配置）对照
    uni_eval = cv_eval(X_uni, y_uni, folds, chosen["lr"], chosen["l2"])
    selected = {
        "cv": {"n_splits": 5, "seed": 42, "epochs": EPOCHS}, "labels": labels,
        "features": {"bigram_vocab": len(vocab), "unigram_vocab": len(vocab_uni)},
        "best_grid": best, "best_mean_f1": best["f1_mean"], "best_std": best["f1_std"],
        "one_se": round(float(se), 4), "threshold": round(float(thresh), 4),
        "n_candidates_within_1se": len(candidates),
        "chosen": chosen, "unigram_baseline_same_config": {
            "f1_mean": round(uni_eval["f1_mean"], 4), "f1_std": round(uni_eval["f1_std"], 4),
            "acc_mean": round(uni_eval["acc_mean"], 4)},
        "note": ("最终选择不一定是指标最高的一组：最高均值受单次划分/随机初始化波动影响，"
                 "且更高 l2 对应更强正则、更简单的模型；在 1-SE 规则内选择正则最强、更稳定的配置，"
                 "泛化风险更低。"),
    }
    with open(os.path.join(OUT, "lr_selected.json"), "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)

    # ---------- 画图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    # 中文字体（Windows 自带 SimHei/MS YaHei，找不到则退回 DejaVu 仍可显示英文）
    for name in ["SimHei", "Microsoft YaHei"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)
    for l2 in curve_l2s:
        rows = [r for r in conv_rows if r["l2"] == l2]
        ep = [r["epoch"] for r in rows]
        axes[0].plot(ep, [r["train_loss"] for r in rows], label=f"train l2={l2}")
        axes[0].plot(ep, [r["val_loss"] for r in rows], linestyle="--", label=f"val l2={l2}")
        axes[1].plot(ep, [r["val_acc"] for r in rows], label=f"l2={l2}")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("cross-entropy loss")
    axes[0].set_title("LR convergence: train/val loss (lr=0.5, 5-fold mean)")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7, ncol=2)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val accuracy")
    axes[1].set_title("LR validation accuracy under different L2")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_lr_convergence.png"))
    plt.close(fig)

    # ---------- 网格结果图：mean F1 heatmap-like line chart ----------
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
    for lr in lrs:
        rows = sorted([r for r in grid_rows if r["lr"] == lr], key=lambda r: r["l2"])
        ax.errorbar([r["l2"] for r in rows], [r["f1_mean"] for r in rows],
                    yerr=[r["f1_std"] for r in rows], marker="o", capsize=3, label=f"lr={lr}")
    ax.set_xscale("log"); ax.set_xlabel("L2 coefficient (log scale)")
    ax.set_ylabel("5-fold Macro-F1 (mean ± std)")
    ax.set_title("LR grid search: Macro-F1 vs L2")
    ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_lr_grid.png"))
    plt.close(fig)

    print(json.dumps({"best_grid": best, "chosen": chosen, "1se": selected["one_se"],
                      "unigram_baseline": selected["unigram_baseline_same_config"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
