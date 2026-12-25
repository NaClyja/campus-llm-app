# -*- coding: utf-8 -*-
"""大模型模块单元测试：证据 span 可回溯、结构化输出、解析失败重试、离线降级。"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ml"))
import data as D  # noqa: E402
import llm_client as LC  # noqa: E402


class TestEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts = D.load_all(os.path.join(ROOT, "data"))["texts"]

    def test_spans_are_exact_substrings(self):
        for t in self.texts:
            spans = LC.extract_evidence_spans(t["text"], t["label"])
            for sp in spans:
                self.assertEqual(t["text"][sp["start"]:sp["end"]], sp["quote"])
                self.assertGreater(len(sp["quote"]), 0)
            if t["label"] != "normal":
                # 正常标注噪声(groupB)可能无对应词，其余必须有证据
                if t["label_source"] == "groupA":
                    self.assertGreaterEqual(len(spans), 1, t["text"])

    def test_normal_has_no_evidence(self):
        self.assertEqual(LC.extract_evidence_spans("今晚七点图书馆自习，有人一起吗", "normal"), [])

    def test_validate_evidence(self):
        text = "专业代写，包过，加微信"
        spans = LC.extract_evidence_spans(text, "ad")
        ok, err = LC.validate_evidence(text, spans)
        self.assertTrue(ok, err)
        bad = [{"quote": "不存在的片段", "start": 0, "end": 3}]
        ok2, _ = LC.validate_evidence(text, bad)
        self.assertFalse(ok2)


class TestModerate(unittest.TestCase):
    def test_mock_profile_and_schema(self):
        cli = LC.LLMClient(backend="mock")
        self.assertEqual(cli.model, "rule-mock-v1")
        r = cli.moderate("专业代写，包过，加微信")
        for key in ["label", "confidence", "rationale", "evidence", "evidence_spans",
                    "evidence_valid", "backend", "model", "degraded", "retries", "latency_ms"]:
            self.assertIn(key, r)
        self.assertEqual(r["label"], "ad")
        self.assertTrue(r["evidence_valid"])
        self.assertIn(r["evidence"], "专业代写，包过，加微信")
        self.assertFalse(r["degraded"])

    def test_retry_then_success(self):
        class RetryClient(LC.LLMClient):
            def __init__(self):
                super().__init__(backend="mock", max_retries=2)
                self.n = 0

            def _chat_raw(self, messages, temperature=0.2, max_tokens=512):
                self.n += 1
                self.stats["calls"] += 1
                if self.n <= 2:
                    return "抱歉，我无法输出 JSON。"
                return json.dumps({"label": "ad", "confidence": 0.9, "rationale": "命中引流词"})

        cli = RetryClient()
        r = cli.moderate("低价出售答案，加微信")
        self.assertEqual(r["retries"], 2)
        self.assertEqual(r["label"], "ad")
        self.assertFalse(r["degraded"])
        self.assertTrue(r["evidence_valid"])

    def test_invalid_label_retries_then_degrades(self):
        class BadClient(LC.LLMClient):
            def _chat_raw(self, messages, temperature=0.2, max_tokens=512):
                return json.dumps({"label": "spam", "confidence": 0.5})

        cli = BadClient(backend="mock", max_retries=2)
        r = cli.moderate("今晚七点图书馆自习，有人一起吗")
        self.assertTrue(r["degraded"])
        self.assertEqual(r["label"], "normal")
        self.assertEqual(r["retries"], 2)

    def test_network_failure_degrades_offline(self):
        cli = LC.LLMClient(backend="local", base_url="http://127.0.0.1:1/v1",
                           max_retries=0, timeout=0.2)
        r = cli.moderate("宿舍 3 栋 402 钥匙我配了一把")
        self.assertTrue(r["degraded"])
        self.assertEqual(r["label"], "privacy")
        self.assertTrue(r["evidence_valid"])


if __name__ == "__main__":
    unittest.main()
