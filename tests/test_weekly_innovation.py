"""Unit and mock pipeline tests for Visual Decoding Weekly Innovation digest."""

from __future__ import annotations

import contextlib
import datetime
import io
import json
import os
import pathlib
import smtplib
import sys
import tempfile
import unittest
from email.message import EmailMessage

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import paper_resources as pr  # noqa: E402
import papers_digest as pd  # noqa: E402
import weekly_innovation as wi  # noqa: E402


def _make_meta(idx: int, pub_date: str, title: str, arxiv_id: str = "") -> pr.PaperMeta:
    link = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else f"https://europepmc.org/article/MED/9000{idx}"
    return pr.PaperMeta(
        title=title,
        abstract=f"Cross-subject fMRI visual decoding on NSD for paper {idx} comparing with MindEye2 and MindAligner.",
        raw_abstract=f"Cross-subject fMRI visual decoding on NSD for paper {idx} comparing with MindEye2 and MindAligner.",
        published=pub_date,
        link=link,
        source="arXiv 预印本" if arxiv_id else "Europe PMC · NeuroImage",
        norm_key=pd.normalize_title_key(title),
        arxiv_id=arxiv_id,
    )


class WeeklyInnovationTests(unittest.TestCase):
    def test_select_weekly_candidates_prefers_recent_and_widens_window(self) -> None:
        today = datetime.date(2026, 12, 24)
        pool = {}
        # 3 very recent papers (within 30 days)
        for i in range(3):
            m = _make_meta(i, f"2026-12-{10 + i:02d}", f"Recent Paper {i}: Cross-Subject fMRI Decoding", f"2612.000{i}")
            pool[m.norm_key] = (1000 + i, m)
        # 6 older papers (within 90 days)
        for i in range(3, 9):
            m = _make_meta(i, f"2026-10-{10 + i:02d}", f"Autumn Paper {i}: Cross-Subject fMRI Decoding", f"2610.000{i}")
            pool[m.norm_key] = (900 + i, m)

        picked = wi.select_weekly_candidates(pool, set(), today, target_papers=8, max_papers=10)
        self.assertEqual(len(picked), 8)
        # First 3 must be the recent 30-day papers
        self.assertTrue(all(p.published.startswith("2026-12") for p in picked[:3]))

        # Fewer than min_papers unseen -> returns empty
        all_seen = {m.norm_key for _, m in pool.values()}
        all_seen.remove(pd.normalize_title_key("Recent Paper 0: Cross-Subject fMRI Decoding"))
        self.assertEqual(wi.select_weekly_candidates(pool, all_seen, today, min_papers=2), [])

    def test_weekly_pipeline_smtp_retry_dedup_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seen_path = pathlib.Path(tmp) / "weekly_papers_seen.json"
            res_cache_path = pathlib.Path(tmp) / "paper_resources_cache.json"

            p1 = _make_meta(1, "2026-12-21", "UniBraD: Unified Brain Decoding", "2612.34929")
            p2 = _make_meta(2, "2026-12-17", "MindPrism: Structured fMRI Reconstruction", "2612.05150")
            p3 = _make_meta(3, "2026-12-12", "DeID-Aligner: Cross-Subject Semantic Alignment")

            def mock_retrieve(today: datetime.date):
                return {
                    p1.norm_key: (1100, p1),
                    p2.norm_key: (1080, p2),
                    p3.norm_key: (1050, p3),
                }

            class StubMatcher(pr.PaperResourceMatcher):
                def match(self, paper: pr.PaperMeta) -> pr.ResourceMatch:
                    if paper.arxiv_id == "2612.34929":
                        return pr.ResourceMatch(
                            status=pr.STATUS_AUTHOR,
                            repo_url="https://github.com/Yulia-lin/UniBraD",
                            last_updated="2026-12-21",
                            checked_at="2026-12-24T00:00:00Z",
                        )
                    return pr.ResourceMatch(
                        status=pr.STATUS_NOT_FOUND,
                        checked_at="2026-12-24T00:00:00Z",
                    )

            def mock_synth(items, api_key: str):
                return (
                    {
                        "theme_summary": "本周三篇论文聚焦跨被试脑视觉解码的统一表征与结构化条件对齐。",
                        "papers_brief": [
                            {"id": 1, "zh": "统一多模态脑解码", "method_tag": "UniBraD", "key_takeaway": "共享脑 token 统一多任务。"},
                            {"id": 2, "zh": "结构化条件重建", "method_tag": "MindPrism", "key_takeaway": "频率分离与 token 残差降低幻觉。"},
                            {"id": 3, "zh": "去身份功能对齐", "method_tag": "DeID-Aligner", "key_takeaway": "DIT-GAT 抑制被试身份线索。"},
                        ],
                        "dimensions": [
                            {"name": "被试对齐", "comparison": "[1] 用共享脑 token，[3] 用去身份图注意力。", "gap": "缺少在相同被试划分下的直接对照。"},
                            {"name": "少样本学习", "comparison": "[3] 聚焦有限 fMRI 数据；[1][2] 未系统报告 1h 少样本曲线。", "gap": "极低样本量下稳定性未知。"},
                            {"name": "泛化能力", "comparison": "[3] 验证跨被试泛化；[2] 仅报告 NSD 单被试指标。", "gap": "跨数据集（NSD 到 THINGS）迁移验证不足。"},
                            {"name": "多源融合", "comparison": "[1] 融合多模态数据；[3] 利用多源被试对齐。", "gap": "源被试数量扩展规律尚未分析。"},
                            {"name": "实验设计", "comparison": "[2] 在测试时做 token 干预；[1] 未做留一被试消融。", "gap": "跨被试留一法基线口径不统一。"},
                            {"name": "潜在创新", "comparison": "可将 [3] 的去身份对齐模块接入 [2] 的结构化条件重建骨干。", "gap": "需验证去身份是否损失低层空间细节。"},
                        ],
                        "innovations": [
                            {
                                "title": "去身份特征对齐 + 结构化残差重建",
                                "motivation": "[2] 缺少跨被试对齐，[3] 缺少细粒度空间条件解耦。",
                                "combination": "在 MindEye2/MindAligner 同口径 NSD 划分上对比。",
                                "validation_plan": "留一被试 1h 微调下测 PixCorr 与高层 CLIP 相似度。",
                                "novelty_risk": "需查重近期跨被试去混淆表征工作。",
                            }
                        ],
                    },
                    {"prompt_tokens": 2100, "completion_tokens": 950, "total_tokens": 3050},
                )

            sent_msgs: list[EmailMessage] = []

            def failing_smtp(msg: EmailMessage, addr: str, auth: str) -> None:
                raise smtplib.SMTPException("simulated SMTP failure")

            def ok_smtp(msg: EmailMessage, addr: str, auth: str) -> None:
                sent_msgs.append(msg)

            old_env = {k: os.environ.get(k) for k in ("KEY", "QQ", "AUTH")}
            os.environ["KEY"] = "sk-weekly-secret"
            os.environ["QQ"] = "987654321@qq.com"
            os.environ["AUTH"] = "weekly-smtp-auth"
            try:
                # Run 1: SMTP fails -> weekly_papers_seen.json MUST NOT be written
                with self.assertRaises(Exception):
                    wi.run_weekly_digest(
                        weekly_seen_path=seen_path,
                        resource_cache_path=res_cache_path,
                        today=datetime.date(2026, 12, 24),
                        retrieve_fn=mock_retrieve,
                        synthesize_fn=mock_synth,
                        matcher=StubMatcher(),
                        smtp_fn=failing_smtp,
                    )
                self.assertFalse(seen_path.exists())
                self.assertTrue(res_cache_path.exists())

                # Run 2: SMTP succeeds -> all 6 dimensions + disclaimer + tokens present, no secret leaks
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    res = wi.run_weekly_digest(
                        weekly_seen_path=seen_path,
                        resource_cache_path=res_cache_path,
                        today=datetime.date(2026, 12, 24),
                        retrieve_fn=mock_retrieve,
                        synthesize_fn=mock_synth,
                        matcher=StubMatcher(),
                        smtp_fn=ok_smtp,
                    )
                logs = buf.getvalue()
                self.assertNotIn("987654321@qq.com", logs)
                self.assertNotIn("sk-weekly-secret", logs)
                self.assertNotIn("weekly-smtp-auth", logs)
                self.assertTrue(res["sent"])
                self.assertEqual(res["selected_count"], 3)
                self.assertEqual(len(sent_msgs), 1)
                body = sent_msgs[0].get_content()
                for dim_name, _ in wi.REQUIRED_DIMENSIONS:
                    self.assertIn(f"【{dim_name}】", body)
                self.assertIn("https://github.com/Yulia-lin/UniBraD", body)
                self.assertIn("文献查重和实验验证", body)
                self.assertIn("DeepSeek · 输入 2100 · 输出 950 · 总计 3050 tokens", body)
                self.assertTrue(seen_path.exists())

                # Run 3: Same papers -> skipped, no duplicate email
                res3 = wi.run_weekly_digest(
                    weekly_seen_path=seen_path,
                    resource_cache_path=res_cache_path,
                    today=datetime.date(2026, 12, 24),
                    retrieve_fn=mock_retrieve,
                    synthesize_fn=mock_synth,
                    matcher=StubMatcher(),
                    smtp_fn=ok_smtp,
                )
                self.assertFalse(res3["sent"])
                self.assertEqual(res3["selected_count"], 0)
                self.assertEqual(len(sent_msgs), 1)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
