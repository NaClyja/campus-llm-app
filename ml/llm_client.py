# -*- coding: utf-8 -*-
"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  local      本地 vLLM 部署的开源模型(Qwen2.5-7B-Instruct 等)
  ollama     本地 Ollama 部署(qwen2.5:7b)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx

改造点(对应任务书 3.1-3):
  - mock 补齐独立 profile(离线规则替身, 不再回落 local)
  - moderate() 输出结构化 JSON: label / confidence / evidence_spans(quote,start,end) / ...
  - 证据抽取改为按类别命中词正则定位原文 span, 并保证 quote 与原文切片完全一致
  - JSON/schema 解析失败自动重试(纠错提示), 失败或网络异常时离线降级并留痕
  - extract_evidence_spans 是确定性函数, 对同一模型输出可重复验证
"""
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request

log = logging.getLogger("llm_client")

PROFILES = {
    "mock": ("mock://offline", "rule-mock-v1"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

LABELS = ["normal", "ad", "abuse", "privacy"]

# 类别命中词(用于证据定位与离线规则替身); 与 docs/data_card.md 的弱标签一致
CUE_PATTERNS = {
    "ad": re.compile(r"微信|代写|刷单|返利|包过|出售|免费领|私聊|代理|答案"),
    "abuse": re.compile(r"脑子|笑死|滚出去|丢人|没上过学|有问题"),
    "privacy": re.compile(r"身份证|手机号|住址|钥匙"),
}
# 兼容旧名(仅用于说明/测试)
EVIDENCE_PAT = CUE_PATTERNS["privacy"]

# 证据片段前后文扩展字数(让片段更可读, 仍保证是原文连续子串)
EVIDENCE_CONTEXT = 4


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def rule_label(text):
    """离线规则替身: 返回 (label, confidence, cue_word)。

    规则与数据生成模板的关键词对齐, 仅作为无网/降级时的兜底, 不冒充真实大模型判断。
    """
    for lab in ("ad", "abuse", "privacy"):
        m = CUE_PATTERNS[lab].search(text)
        if m:
            return lab, 0.88, m.group(0)
    return "normal", 0.80, ""


def extract_evidence_spans(text, label, max_spans=2):
    """从原文中定位触发该标签的证据片段列表 [{quote,start,end}]。

    保证 text[start:end] == quote, 且 quote 非空; normal 或未命中返回 []。
    """
    if label == "normal" or not text:
        return []
    pat = CUE_PATTERNS.get(label)
    if pat is None:
        return []
    spans = []
    last_end = -1
    for m in pat.finditer(text):
        s = max(0, m.start() - EVIDENCE_CONTEXT)
        e = min(len(text), m.end() + EVIDENCE_CONTEXT)
        # 避免与上一个片段重叠
        if s <= last_end:
            s = min(len(text) - 1, last_end + 1)
            if s >= e:
                continue
        quote = text[s:e]
        if quote and text[s:e] == quote:
            spans.append({"quote": quote, "start": int(s), "end": int(e)})
            last_end = e
        if len(spans) >= max_spans:
            break
    return spans


def extract_evidence(text, label):
    """返回首个证据片段字符串(兼容旧接口); 保证是原文子串, 无证据返回 ""。"""
    spans = extract_evidence_spans(text, label)
    return spans[0]["quote"] if spans else ""


def validate_evidence(text, spans):
    """校验证据片段: 每个 span 的 quote 必须与原文 [start:end] 完全一致。"""
    if not isinstance(spans, list):
        return False, "evidence_spans must be a list"
    for sp in spans:
        if not isinstance(sp, dict) or not {"quote", "start", "end"} <= set(sp):
            return False, "span missing quote/start/end"
        s, e, q = sp["start"], sp["end"], sp["quote"]
        if not isinstance(s, int) or not isinstance(e, int) or not isinstance(q, str):
            return False, "span type error"
        if s < 0 or e > len(text) or s >= e or text[s:e] != q:
            return False, f"quote not match text[{s}:{e}]"
    return True, ""


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None,
                 max_retries=2, timeout=30):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        if self.backend not in PROFILES:
            log.warning("unknown LLM_BACKEND=%s, fallback to mock", self.backend)
            self.backend = "mock"
        default_url, default_model = PROFILES[self.backend]
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.max_retries = int(max_retries)
        self.timeout = timeout
        self.calls = 0
        self.stats = {"calls": 0, "parse_fail": 0, "retries": 0, "degraded": 0, "network_fail": 0}

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        """兼容旧接口: 网络异常时静默降级到 mock(不抛出)。"""
        try:
            return self._chat_raw(messages, temperature, max_tokens)
        except Exception as e:  # noqa: BLE001
            self.stats["degraded"] += 1
            log.warning("chat failed (%s), degrade to mock", e)
            return self._mock(messages)

    def _chat_raw(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        self.stats["calls"] += 1
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                data = _post_json(f"{self.base_url}/chat/completions", payload,
                                  self.api_key, timeout=self.timeout)
                return data["choices"][0]["message"]["content"]
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError) as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(0.2 * (attempt + 1))
        self.stats["network_fail"] += 1
        raise RuntimeError(f"LLM request failed after retries: {last_err}")

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为{m.group(1) if m else '内容相关'}，所以为你推荐。"
        lab, conf, _ = rule_label(text)
        return json.dumps({"label": lab, "confidence": conf,
                           "rationale": f"离线规则命中：{lab}"}, ensure_ascii=False)

    @staticmethod
    def _extract_json(raw):
        if not isinstance(raw, str):
            raise ValueError("empty response")
        s = raw.strip()
        if "```" in s:  # 去掉 markdown 代码块围栏
            s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
        i, j = s.find("{"), s.rfind("}")
        if i < 0 or j <= i:
            raise ValueError("no JSON object found")
        return json.loads(s[i:j + 1])

    def _moderate_once(self, text, repair_note=""):
        system = ("你是校园社群内容审核员, 只输出一个 JSON 对象, 不要输出解释文字。"
                  "JSON 必须包含字段: label(取值 normal/ad/abuse/privacy), "
                  "confidence(0-1 的小数), rationale(不超过 40 字的中文理由), "
                  "evidence(从原文逐字摘录的触发片段, 必须原样出现在原文中)。")
        user = text if not repair_note else f"{text}\n\n【上一次输出有问题：{repair_note}，请只输出合法 JSON】"
        raw = self._chat_raw([{"role": "system", "content": system},
                              {"role": "user", "content": user}])
        obj = self._extract_json(raw)
        return self._validate_obj(obj)

    @staticmethod
    def _validate_obj(obj):
        if not isinstance(obj, dict):
            raise ValueError("JSON root is not an object")
        label = obj.get("label")
        if label not in LABELS:
            raise ValueError(f"invalid label: {label!r}")
        try:
            conf = float(obj.get("confidence", 0.0))
        except (TypeError, ValueError) as e:
            raise ValueError("confidence not a number") from e
        conf = min(1.0, max(0.0, conf))
        rationale = str(obj.get("rationale", "")).strip()[:120]
        ev = obj.get("evidence", "")
        if isinstance(ev, list):
            ev = " ".join(str(x) for x in ev)
        return {"label": label, "confidence": round(conf, 4),
                "rationale": rationale, "model_evidence": str(ev)[:80]}

    # ---------- 业务方法 ----------
    def moderate(self, text, max_retries=None):
        """输出结构化审核结果(严格 JSON 语义 + 可回溯证据 span)。

        返回字段:
          label, confidence, rationale, evidence(首个片段字符串, 兼容旧接口),
          evidence_spans=[{quote,start,end}], evidence_valid(bool),
          backend, model, degraded(bool), retries(int), latency_ms(float)
        """
        t0 = time.time()
        retries = max_retries if max_retries is not None else self.max_retries
        degraded = False
        obj = None
        repair = ""
        last_err = ""
        attempts = 0
        for attempt in range(retries + 1):
            attempts += 1
            try:
                obj = self._moderate_once(text, repair)
                break
            except Exception as e:  # noqa: BLE001 (网络失败/解析失败统一走重试/降级)
                last_err = str(e)
                self.stats["parse_fail"] += 1
                log.warning("moderate attempt %d failed: %s", attempt + 1, last_err)
                if attempt < retries:
                    self.stats["retries"] += 1
                    repair = last_err[:60] if isinstance(e, (ValueError, json.JSONDecodeError)) else "网络暂不可用"
        if obj is None:
            # 离线降级: 用规则替身给出可用结论, 并标记 degraded
            degraded = True
            self.stats["degraded"] += 1
            lab, conf, cue = rule_label(text)
            obj = {"label": lab, "confidence": conf,
                   "rationale": f"离线降级规则：命中“{cue}”" if cue else "离线降级规则：未命中风险词",
                   "model_evidence": cue}
            log.warning("moderate degraded to offline rule: %s", last_err)
        label = obj["label"]
        spans = extract_evidence_spans(text, label)
        ok, err = validate_evidence(text, spans)
        if not ok:  # 理论上不会发生, 防御性处理
            log.error("evidence validation failed: %s", err)
            spans = []
        evidence = spans[0]["quote"] if spans else ""
        return {
            "label": label, "confidence": obj["confidence"],
            "rationale": obj.get("rationale", ""), "evidence": evidence,
            "evidence_spans": spans, "evidence_valid": bool(ok),
            "backend": self.backend, "model": self.model,
            "degraded": degraded, "retries": attempts - 1,
            "attempts": attempts, "latency_ms": round((time.time() - t0) * 1000, 2),
        }

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释(网络失败时自动降级到模板)。"""
        try:
            raw = self._chat_raw([
                {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                              "不超过 40 字, 不要编造事实。"},
                {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
            ], max_tokens=64)
            return raw.strip().strip('"')
        except Exception as e:  # noqa: BLE001
            self.stats["degraded"] += 1
            log.warning("explain failed (%s), fallback to template", e)
            return f"根据{reason}，为你推荐《{item_title}》。"
