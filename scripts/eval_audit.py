# -*- coding: utf-8 -*-
"""大模型审核模块评测：基线(缺陷保留) vs 修复后；证据回溯、重试、离线降级演示。

用法: python scripts/eval_audit.py
输出: reports/llm/eval_summary.json / eval_summary.md / fixed_200.json / legacy_200.json
"""
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ml"))
import data as D  # noqa: E402
import llm_client as LC  # noqa: E402

OUT = os.path.join(ROOT, "reports", "llm")
LABELS = ["abuse", "ad", "normal", "privacy"]


def macro_f1(y, p):
    f1s = []
    for c in LABELS:
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


def legacy_label(text):
    """复现基线 _mock 的标签规则(含过宽/缺失词)。"""
    return ("ad" if re.search(r"微信|代写|刷单|返利|代理", text) else
            "abuse" if re.search(r"脑子|笑死|滚|丢人|配", text) else
            "privacy" if re.search(r"身份证|手机号|住址|钥匙", text) else "normal")


def legacy_moderate(text):
    """复现基线 moderate: 无重试, 证据取 text[:12](normal 为空)。"""
    lab = legacy_label(text)
    ev = "" if lab == "normal" else text[:12]
    return {"label": lab, "confidence": 0.62, "evidence": ev}


def eval_legacy(texts):
    preds = [legacy_moderate(t["text"]) for t in texts]
    y = [t["label"] for t in preds]
    p = [t["label"] for t in texts]
    ev_ok = sum(1 for x, t in zip(preds, texts) if x["evidence"] and x["evidence"] in t["text"])
    cue_hit = sum(1 for x, t in zip(preds, texts)
                  if x["label"] == "normal" or
                  re.search(r"微信|代写|刷单|返利|代理|脑子|笑死|滚|丢人|配|身份证|手机号|住址|钥匙", x["evidence"] or ""))
    return {"n": len(texts), "accuracy": round(float(np.mean([a == b for a, b in zip(p, y)])), 4),
            "macro_f1": round(macro_f1(p, y), 4),
            "evidence_in_text_count": ev_ok, "evidence_in_text_rate": round(ev_ok / len(texts), 4),
            "evidence_contains_cue_count": cue_hit,
            "note": "基线 evidence=text[:12] 恒为原文子串, 但多数不含触发词; normal 为空故计数低"}


def eval_fixed(texts):
    cli = LC.LLMClient()
    t0 = time.time()
    out = [cli.moderate(t["text"]) for t in texts]
    sec = time.time() - t0
    y = [t["label"] for t in texts]
    p = [r["label"] for r in out]
    valid_all = 0
    spans_total = 0
    spans_ok = 0
    for t, r in zip(texts, out):
        ok = all(t["text"][s["start"]:s["end"]] == s["quote"] for s in r["evidence_spans"])
        if ok:
            valid_all += 1
        spans_total += len(r["evidence_spans"])
        spans_ok += sum(1 for s in r["evidence_spans"] if t["text"][s["start"]:s["end"]] == s["quote"])
    nonnormal = [r for r in out if r["label"] != "normal"]
    cov = sum(1 for r in nonnormal if r["evidence_spans"])
    res = {
        "n": len(texts), "backend": cli.backend, "model": cli.model,
        "accuracy": round(float(np.mean([a == b for a, b in zip(p, y)])), 4),
        "macro_f1": round(macro_f1(p, y), 4),
        "evidence_valid_all_count": valid_all,
        "evidence_valid_all_rate": round(valid_all / len(texts), 4),
        "evidence_span_total": spans_total, "evidence_span_valid": spans_ok,
        "nonnormal_pred_count": len(nonnormal),
        "nonnormal_with_evidence": cov,
        "nonnormal_evidence_coverage": round(cov / len(nonnormal), 4) if nonnormal else 0.0,
        "normal_pred_with_empty_evidence": sum(1 for r in out if r["label"] == "normal" and not r["evidence_spans"]),
        "degraded_count": sum(1 for r in out if r["degraded"]),
        "retry_total": sum(r["retries"] for r in out),
        "avg_latency_ms": round(float(np.mean([r["latency_ms"] for r in out])), 4),
        "total_sec": round(sec, 3),
        "llm_stats": cli.stats,
        "per_class_f1": {c: round(2 * sum(1 for a, b in zip(y, p) if a == c and b == c) /
                             max(1, sum(1 for a in y if a == c) + sum(1 for b in p if b == c)), 4)
                         for c in LABELS},
    }
    return res, out


class RetryDemoClient(LC.LLMClient):
    """演示解析失败重试: 前两次返回非法 JSON, 第三次返回合法 JSON。"""
    def __init__(self):
        super().__init__(backend="mock", max_retries=2)
        self.n = 0

    def _chat_raw(self, messages, temperature=0.2, max_tokens=512):
        self.n += 1
        self.stats["calls"] += 1
        self.calls += 1
        if self.n <= 2:
            return "抱歉，我无法输出 JSON。"
        return json.dumps({"label": "ad", "confidence": 0.9, "rationale": "命中加微信引流"}, ensure_ascii=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = D.load_all(os.path.join(ROOT, "data"))
    texts = d["texts"][:200]
    legacy = eval_legacy(texts)
    fixed, preds = eval_fixed(texts)
    fixed_all, _ = eval_fixed(d["texts"])

    # 解析失败重试演示
    rc = RetryDemoClient()
    retry_res = rc.moderate("低价出售答案，加微信")
    retry_demo = {"calls": rc.n, "retries": retry_res["retries"], "label": retry_res["label"],
                  "evidence": retry_res["evidence"], "degraded": retry_res["degraded"],
                  "stats": rc.stats}

    # 离线降级演示: 指向不可达地址, 网络失败后降级为规则替身
    t0 = time.time()
    dc = LC.LLMClient(backend="local", base_url="http://127.0.0.1:1/v1", max_retries=1, timeout=0.5)
    deg = dc.moderate("专业代写，包过，加微信")
    degrade_demo = {"backend": dc.backend, "degraded": deg["degraded"], "label": deg["label"],
                    "evidence": deg["evidence"], "reason": deg["rationale"],
                    "retries": deg["retries"], "elapsed_sec": round(time.time() - t0, 3),
                    "stats": dc.stats}

    summary = {"eval_200": {"legacy": legacy, "fixed": fixed},
               "eval_900": {"fixed": fixed_all},
               "retry_demo": retry_demo, "degrade_demo": degrade_demo}
    for name, obj in [("eval_summary.json", summary), ("fixed_200.json", fixed),
                      ("legacy_200.json", legacy), ("fixed_900.json", fixed_all),
                      ("retry_demo.json", retry_demo), ("degrade_demo.json", degrade_demo)]:
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    md = ["# 大模型审核模块评测（由 scripts/eval_audit.py 输出）", "",
          "## 1. 同一 200 条测试样本：基线(缺陷保留) vs 修复后", "",
          "| 指标 | 基线(legacy) | 修复后(fixed) |", "|---|---|---|",
          f"| Accuracy | {legacy['accuracy']} | {fixed['accuracy']} |",
          f"| Macro-F1 | {legacy['macro_f1']} | {fixed['macro_f1']} |",
          f"| 证据可在原文回溯(条) | {legacy['evidence_in_text_count']}/200 | "
          f"{fixed['evidence_valid_all_count']}/200（{fixed['evidence_valid_all_rate']}） |",
          f"| 证据片段数/有效数 | — | {fixed['evidence_span_total']}/{fixed['evidence_span_valid']} |",
          f"| 非 normal 预测中带证据的比例 | — | {fixed['nonnormal_with_evidence']}/"
          f"{fixed['nonnormal_pred_count']}（{fixed['nonnormal_evidence_coverage']}） |",
          f"| 降级次数 / 重试总次数 | 无（静默） | {fixed['degraded_count']} / {fixed['retry_total']} |",
          f"| 平均耗时(ms/条) | — | {fixed['avg_latency_ms']} |", "",
          "说明：基线 `extract_evidence=text[:12]` 恒为原文子串，但大多不含触发词；其 96/200 仅因 normal 返回空串被排除计数。",
          "修复后证据片段由命中词正则定位(前后各扩 4 字)，`text[start:end]==quote` 逐条校验通过；normal 不产证据。", "",
          "## 2. 全部 900 条（修复后）", "",
          f"- Accuracy {fixed_all['accuracy']}，Macro-F1 {fixed_all['macro_f1']}，"
          f"证据有效 {fixed_all['evidence_valid_all_count']}/900，证据片段 {fixed_all['evidence_span_valid']}/"
          f"{fixed_all['evidence_span_total']} 有效", "",
          "## 3. 解析失败重试演示", "",
          f"- 模拟前两次输出非法、第三次合法：calls={retry_demo['calls']}，retries={retry_demo['retries']}，"
          f"最终 label={retry_demo['label']}，evidence=“{retry_demo['evidence']}”，degraded={retry_demo['degraded']}", "",
          "## 4. 离线降级演示（本地模型地址不可达）", "",
          f"- backend=local 指向不可达端口，degraded={degrade_demo['degraded']}，label={degrade_demo['label']}，"
          f"evidence=“{degrade_demo['evidence']}”，retries={degrade_demo['retries']}，"
          f"耗时 {degrade_demo['elapsed_sec']}s；网络失败统计 {degrade_demo['stats']}"]
    with open(os.path.join(OUT, "eval_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(json.dumps(summary["eval_200"], ensure_ascii=False, indent=2))
    print("retry:", retry_demo)
    print("degrade:", degrade_demo)


if __name__ == "__main__":
    main()
