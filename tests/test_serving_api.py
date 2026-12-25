# -*- coding: utf-8 -*-
"""服务层与接口测试：推荐剔除已读、可核验理由、缓存、发布入池、异常处理。"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "app"))
import explain as EX  # noqa: E402
from serving import ServingEngine  # noqa: E402


class TestServing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = ServingEngine(os.path.join(ROOT, "data"))

    def test_recommend_excludes_seen_and_has_evidence(self):
        uid = "u0020"
        i = self.eng.user_index[uid]
        recs = self.eng.recommend(uid, 10)
        self.assertEqual(len(recs), 10)
        for r in recs:
            j = int(r["item_id"][1:]) - 1
            self.assertEqual(self.eng.R[i, j], 0, "不应推荐已交互物品")
            self.assertTrue(r["reason"])
            self.assertIn(r["reason_type"], ("history_same_category", "history_similar",
                                             "cold_start_popular", "new_item_category",
                                             "cold_start_new_item"))
            if r["reason_type"].startswith("history"):
                self.assertTrue(r["evidence_items"])
                self.assertTrue(EX.verify_reason(r, self.eng.R, self.eng.items, i))
            else:
                self.assertEqual(r["evidence_items"], [])

    def test_cache_hit_and_version_invalidation(self):
        uid = "u0020"
        a = self.eng.recommend(uid, 5)
        size1 = len(self.eng.cache)
        b = self.eng.recommend(uid, 5)
        self.assertEqual(size1, len(self.eng.cache))
        self.assertEqual(a, b)
        ni = self.eng.publish("今晚七点图书馆自习，有人一起吗", owner_id=uid)
        self.assertIsNotNone(ni["item_id"])
        self.assertGreater(self.eng.version, 1)

    def test_publish_enters_pool_for_some_users(self):
        # 找一个在「课程资料」类别上有交互的用户
        cat = "课程资料"
        cat_idx = self.eng.cat_to_idx[cat]
        target = None
        for i in range(self.eng.n_u):
            if self.eng.R[i, cat_idx].sum() > 0:
                target = f"u{i+1:04d}"
                break
        self.eng.publish("课程资料分享：第三章课后题答案已整理", owner_id=target)
        recs = self.eng.recommend(target, 20)
        self.assertTrue(any(r.get("is_new") for r in recs), "发布内容应进入推荐池")

    def test_batch_recommend(self):
        uids = ["u0020", "u0021", "u0022"]
        res = self.eng.recommend_batch(uids, 5)
        self.assertEqual(set(res), set(uids))
        for uid in uids:
            self.assertEqual(len(res[uid]), 5)


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        import main as M  # app/main.py
        cls.client = TestClient(M.app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_stats_and_login(self):
        r = self.client.get("/api/stats")
        self.assertEqual(r.status_code, 200)
        s = r.json()
        self.assertEqual(s["users"], 320)
        self.assertEqual(s["llm_backend"], "mock")
        r = self.client.post("/api/login", json={"user_id": "u0001"})
        self.assertEqual(r.status_code, 200)
        r = self.client.post("/api/login", json={"user_id": "u9999"})
        self.assertEqual(r.status_code, 404)

    def test_recommend_endpoint(self):
        r = self.client.get("/api/recommend", params={"user_id": "u0020", "k": 5})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(len(data), 5)
        self.assertIn("reason", data[0])
        self.assertIn("breakdown", data[0])
        self.assertEqual(self.client.get("/api/recommend", params={"user_id": "u9999"}).status_code, 404)
        self.assertEqual(self.client.get("/api/recommend", params={"user_id": "u0020", "k": 0}).status_code, 422)

    def test_publish_audit_flow(self):
        r = self.client.post("/api/publish", json={"text": "低价出售答案，加微信", "user_id": "u0020"})
        self.assertEqual(r.status_code, 200)
        js = r.json()
        self.assertEqual(js["audit"]["label"], "ad")
        self.assertFalse(js["published"])
        r2 = self.client.post("/api/publish", json={"text": "今晚七点图书馆自习，有人一起吗", "user_id": "u0020"})
        js2 = r2.json()
        self.assertTrue(js2["published"])
        self.assertTrue(js2["item_id"])
        aid = js2["audit_id"]
        detail = self.client.get(f"/api/audit/{aid}")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["audit_id"], aid)
        self.assertEqual(self.client.get("/api/audit/notfound").status_code, 404)
        self.assertEqual(self.client.post("/api/publish", json={"text": "a"}).status_code, 400)

    def test_batch_endpoint(self):
        r = self.client.post("/api/recommend/batch", json={"user_ids": ["u0020", "u0021"], "k": 5})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["count"], 2)
        self.assertEqual(self.client.post("/api/recommend/batch", json={"user_ids": []}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
