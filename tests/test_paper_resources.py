"""Unit and end-to-end mock tests for Visual Decoding Papers resource matching."""

from __future__ import annotations

import base64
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


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _json_resp(url: str, payload: object, status: int = 200, headers: dict[str, str] | None = None) -> pr.HttpResponse:
    return pr.HttpResponse(
        status=status,
        body=json.dumps(payload).encode("utf-8"),
        headers=headers or {},
        final_url=url,
    )


def _html_resp(url: str, html: str, status: int = 200) -> pr.HttpResponse:
    return pr.HttpResponse(
        status=status,
        body=html.encode("utf-8"),
        headers={"content-type": "text/html"},
        final_url=url,
    )


def _make_paper(**kwargs) -> pr.PaperMeta:
    defaults = dict(
        title="NeuroBridge: Cross-Subject fMRI Visual Decoding with Few-Shot Alignment",
        abstract=(
            "Cross-subject fMRI visual decoding on the Natural Scenes Dataset (NSD) remains challenging "
            "when transferring to new subjects with limited scanning time. We compare with MindEye2 and MindAligner."
        ),
        raw_abstract=(
            "Cross-subject fMRI visual decoding on the Natural Scenes Dataset (NSD) remains challenging "
            "when transferring to new subjects with limited scanning time. We compare with MindEye2 and MindAligner."
        ),
        published="2026-11-10",
        link="https://arxiv.org/abs/2611.01234",
        source="arXiv 预印本",
        norm_key=pd.normalize_title_key("NeuroBridge: Cross-Subject fMRI Visual Decoding with Few-Shot Alignment"),
        arxiv_id="2611.01234",
        authors=["Alice Chen", "Bob Zhang"],
        pdf_url="https://arxiv.org/pdf/2611.01234.pdf",
        is_open_access=True,
    )
    defaults.update(kwargs)
    if "norm_key" not in kwargs and "title" in kwargs:
        defaults["norm_key"] = pd.normalize_title_key(defaults["title"])
    return pr.PaperMeta(**defaults)


class PaperResourceMatcherTests(unittest.TestCase):
    def test_author_implementation_from_arxiv_comment(self) -> None:
        paper = _make_paper(comment="Accepted at NeurIPS 2026. Code: https://github.com/alicechen/NeuroBridge")
        readme = """
# NeuroBridge
Official PyTorch implementation of "NeuroBridge: Cross-Subject fMRI Visual Decoding with Few-Shot Alignment" (arXiv:2611.01234).
Pretrained weights are available at https://huggingface.co/alicechen/neurobridge-nsd.
Training requires 1x A100 (80GB); inference runs on RTX 3090 (24GB).
We provide new-subject adaptation scripts in `adapt_subject.py` on NSD (subj01/02/05/07).
"""
        routes = {
            "https://huggingface.co/api/papers/2611.01234": _json_resp(
                "https://huggingface.co/api/papers/2611.01234", {}, status=404
            ),
            "https://api.github.com/repos/alicechen/NeuroBridge": _json_resp(
                "https://api.github.com/repos/alicechen/NeuroBridge",
                {
                    "name": "NeuroBridge",
                    "full_name": "alicechen/NeuroBridge",
                    "description": "Official code for NeuroBridge (arXiv:2611.01234)",
                    "pushed_at": "2026-11-18T10:00:00Z",
                    "license": {"spdx_id": "MIT"},
                    "size": 1200,
                    "homepage": "https://alicechen.github.io/neurobridge/",
                },
            ),
            "https://api.github.com/repos/alicechen/NeuroBridge/readme": _json_resp(
                "https://api.github.com/repos/alicechen/NeuroBridge/readme",
                {"encoding": "base64", "content": _b64(readme)},
            ),
            "https://api.github.com/repos/alicechen/NeuroBridge/contents": _json_resp(
                "https://api.github.com/repos/alicechen/NeuroBridge/contents",
                [
                    {"name": "README.md", "type": "file"},
                    {"name": "train.py", "type": "file"},
                    {"name": "adapt_subject.py", "type": "file"},
                    {"name": "models", "type": "dir"},
                ],
            ),
            "https://api.github.com/repos/alicechen/NeuroBridge/releases?per_page=3": _json_resp(
                "https://api.github.com/repos/alicechen/NeuroBridge/releases?per_page=3", []
            ),
        }

        def transport(url: str, headers: dict[str, str], timeout: float) -> pr.HttpResponse:
            return routes.get(url, pr.HttpResponse(404, b"", {}, url, error="http_404"))

        matcher = pr.PaperResourceMatcher(http_client=pr.HttpClient(transport=transport))
        res = matcher.match(paper)
        self.assertEqual(res.status, pr.STATUS_AUTHOR)
        self.assertEqual(res.status_label, "作者实现")
        self.assertEqual(res.repo_url, "https://github.com/alicechen/NeuroBridge")
        self.assertEqual(res.last_updated, "2026-11-18")
        self.assertEqual(res.license_name, "MIT")
        self.assertFalse(res.is_placeholder)
        self.assertIn("huggingface.co/alicechen/neurobridge-nsd", res.weights_info)
        self.assertIn("公开下载", res.weights_info)
        self.assertIn("训练 1x A100 (80GB)", res.hardware_info)
        self.assertIn("推理 RTX 3090 (24GB)", res.hardware_info)
        self.assertIn("NSD", res.dataset_info)
        block = pr.format_resource_block(res)
        self.assertIn("代码归属　作者实现", block)
        self.assertIn("最近更新 2026-11-18", block)

    def test_author_implementation_via_project_page(self) -> None:
        paper = _make_paper(
            raw_abstract=(
                "Cross-subject fMRI visual decoding on NSD. Project page: https://neuro-lab.github.io/neurobridge/."
            )
        )
        proj_html = """
<html><head><title>NeuroBridge</title></head>
<body><h1>NeuroBridge: Cross-Subject fMRI Visual Decoding with Few-Shot Alignment</h1>
<a href="https://github.com/neuro-lab/NeuroBridge">Code</a>
<a href="https://huggingface.co/neuro-lab/neurobridge-ckpt">Weights</a>
</body></html>
"""
        readme = "# NeuroBridge\nOfficial implementation of NeuroBridge: Cross-Subject fMRI Visual Decoding with Few-Shot Alignment."

        routes = {
            "https://neuro-lab.github.io/neurobridge/": _html_resp("https://neuro-lab.github.io/neurobridge/", proj_html),
            "https://api.github.com/repos/neuro-lab/NeuroBridge": _json_resp(
                "https://api.github.com/repos/neuro-lab/NeuroBridge",
                {
                    "name": "NeuroBridge",
                    "full_name": "neuro-lab/NeuroBridge",
                    "description": "Official code",
                    "pushed_at": "2026-11-20T00:00:00Z",
                    "license": {"spdx_id": "Apache-2.0"},
                    "size": 900,
                },
            ),
            "https://api.github.com/repos/neuro-lab/NeuroBridge/readme": _json_resp(
                "https://api.github.com/repos/neuro-lab/NeuroBridge/readme",
                {"encoding": "base64", "content": _b64(readme)},
            ),
            "https://api.github.com/repos/neuro-lab/NeuroBridge/contents": _json_resp(
                "https://api.github.com/repos/neuro-lab/NeuroBridge/contents",
                [{"name": "README.md", "type": "file"}, {"name": "src", "type": "dir"}],
            ),
            "https://api.github.com/repos/neuro-lab/NeuroBridge/releases?per_page=3": _json_resp(
                "https://api.github.com/repos/neuro-lab/NeuroBridge/releases?per_page=3", []
            ),
        }

        def transport(url: str, headers: dict[str, str], timeout: float) -> pr.HttpResponse:
            return routes.get(url, pr.HttpResponse(404, b"", {}, url, error="http_404"))

        res = pr.PaperResourceMatcher(http_client=pr.HttpClient(transport=transport)).match(paper)
        self.assertEqual(res.status, pr.STATUS_AUTHOR)
        self.assertEqual(res.project_page, "https://neuro-lab.github.io/neurobridge/")
        self.assertEqual(res.repo_url, "https://github.com/neuro-lab/NeuroBridge")
        self.assertIn("https://neuro-lab.github.io/neurobridge/", res.evidence_urls)

    def test_author_placeholder_repo(self) -> None:
        paper = _make_paper(comment="Code: https://github.com/alicechen/NeuroBridge")
        readme = "# NeuroBridge\nOfficial repo for arXiv:2611.01234. Code will be released upon acceptance. Stay tuned!"
        routes = {
            "https://api.github.com/repos/alicechen/NeuroBridge": _json_resp(
                "https://api.github.com/repos/alicechen/NeuroBridge",
                {
                    "name": "NeuroBridge",
                    "full_name": "alicechen/NeuroBridge",
                    "description": "Official repo (coming soon)",
                    "pushed_at": "2026-11-11T00:00:00Z",
                    "license": None,
                    "size": 12,
                },
            ),
            "https://api.github.com/repos/alicechen/NeuroBridge/readme": _json_resp(
                "https://api.github.com/repos/alicechen/NeuroBridge/readme",
                {"encoding": "base64", "content": _b64(readme)},
            ),
            "https://api.github.com/repos/alicechen/NeuroBridge/contents": _json_resp(
                "https://api.github.com/repos/alicechen/NeuroBridge/contents",
                [{"name": "README.md", "type": "file"}, {"name": "assets", "type": "dir"}],
            ),
        }

        def transport(url: str, headers: dict[str, str], timeout: float) -> pr.HttpResponse:
            return routes.get(url, pr.HttpResponse(404, b"", {}, url, error="http_404"))

        res = pr.PaperResourceMatcher(http_client=pr.HttpClient(transport=transport)).match(paper)
        self.assertEqual(res.status, pr.STATUS_AUTHOR_PLACEHOLDER)
        self.assertEqual(res.status_label, "作者实现（代码待发布）")
        self.assertTrue(res.is_placeholder)
        self.assertIn("占位", res.repro_hint)

    def test_third_party_reproduction(self) -> None:
        paper = _make_paper()
        readme = """
# NeuroBridge-PyTorch
Unofficial PyTorch re-implementation of "NeuroBridge: Cross-Subject fMRI Visual Decoding with Few-Shot Alignment" (https://arxiv.org/abs/2611.01234).
Pretrained checkpoints available upon request via email.
"""

        def transport(url: str, headers: dict[str, str], timeout: float) -> pr.HttpResponse:
            if url.startswith("https://api.github.com/search/repositories"):
                return _json_resp(
                    url,
                    {"items": [{"full_name": "community-dev/neurobridge-pytorch", "html_url": "https://github.com/community-dev/neurobridge-pytorch"}]},
                )
            if url == "https://api.github.com/repos/community-dev/neurobridge-pytorch":
                return _json_resp(
                    url,
                    {
                        "name": "neurobridge-pytorch",
                        "full_name": "community-dev/neurobridge-pytorch",
                        "description": "Unofficial PyTorch implementation of arXiv:2611.01234",
                        "pushed_at": "2026-12-01T00:00:00Z",
                        "license": {"spdx_id": "MIT"},
                        "size": 450,
                    },
                )
            if url == "https://api.github.com/repos/community-dev/neurobridge-pytorch/readme":
                return _json_resp(url, {"encoding": "base64", "content": _b64(readme)})
            if url == "https://api.github.com/repos/community-dev/neurobridge-pytorch/contents":
                return _json_resp(url, [{"name": "train.py", "type": "file"}, {"name": "README.md", "type": "file"}])
            if url == "https://api.github.com/users/community-dev":
                return _json_resp(url, {"name": "Independent Researcher"})
            if url.endswith("/releases?per_page=3"):
                return _json_resp(url, [])
            return pr.HttpResponse(404, b"", {}, url, error="http_404")

        res = pr.PaperResourceMatcher(http_client=pr.HttpClient(transport=transport)).match(paper)
        self.assertEqual(res.status, pr.STATUS_THIRD_PARTY)
        self.assertEqual(res.status_label, "第三方复现")
        self.assertIn("需申请访问", res.weights_info)

    def test_same_name_and_reference_false_positives_rejected(self) -> None:
        paper = _make_paper(
            title="DeID-Aligner: fine-grained brain-vision semantic alignment for cross-subject visual decoding from limited fMRI data",
            arxiv_id="",
            doi="10.1016/j.neuroimage.2026.122268",
            link="https://europepmc.org/article/MED/42815657",
            source="Europe PMC · NeuroImage",
            authors=["Yin X", "Gan JQ"],
            pdf_url="",
            is_open_access=False,
        )
        # Unrelated popular repo that mentions NSD, fMRI, MindAligner and cites DeID-Aligner ONLY in References
        unrelated_readme = """
# MindAligner
Official code for MindAligner: Explicit Functional Alignment for Cross-Subject Visual Decoding (arXiv:2502.00001).
Uses NSD dataset and compares with MindEye2.
```bibtex
@article{other2025mindaligner,
  title={MindAligner: Explicit Functional Alignment for Cross-Subject Visual Decoding},
  author={Someone Else},
  year={2025}
}
```
## References
- DeID-Aligner: fine-grained brain-vision semantic alignment for cross-subject visual decoding from limited fMRI data (DOI: 10.1016/j.neuroimage.2026.122268).
"""
        awesome_readme = "# Awesome fMRI Visual Decoding\n- DeID-Aligner (2026)\n- MindEye2\n"

        def transport(url: str, headers: dict[str, str], timeout: float) -> pr.HttpResponse:
            if url.startswith("https://api.github.com/search/repositories"):
                return _json_resp(
                    url,
                    {
                        "items": [
                            {"full_name": "otherlab/MindAligner", "html_url": "https://github.com/otherlab/MindAligner"},
                            {"full_name": "curator/awesome-fmri-decoding", "html_url": "https://github.com/curator/awesome-fmri-decoding"},
                        ]
                    },
                )
            if url == "https://api.github.com/repos/otherlab/MindAligner":
                return _json_resp(
                    url,
                    {
                        "name": "MindAligner",
                        "full_name": "otherlab/MindAligner",
                        "description": "Cross-subject fMRI visual decoding on NSD",
                        "pushed_at": "2026-10-01T00:00:00Z",
                        "stargazers_count": 5000,
                        "size": 2000,
                    },
                )
            if url == "https://api.github.com/repos/otherlab/MindAligner/readme":
                return _json_resp(url, {"encoding": "base64", "content": _b64(unrelated_readme)})
            if url == "https://api.github.com/repos/otherlab/MindAligner/contents":
                return _json_resp(url, [{"name": "train.py", "type": "file"}])
            if url == "https://api.github.com/repos/curator/awesome-fmri-decoding":
                return _json_resp(
                    url,
                    {
                        "name": "awesome-fmri-decoding",
                        "full_name": "curator/awesome-fmri-decoding",
                        "description": "Awesome paper list",
                        "pushed_at": "2026-12-01T00:00:00Z",
                        "size": 100,
                    },
                )
            if url == "https://api.github.com/repos/curator/awesome-fmri-decoding/readme":
                return _json_resp(url, {"encoding": "base64", "content": _b64(awesome_readme)})
            return pr.HttpResponse(404, b"", {}, url, error="http_404")

        res = pr.PaperResourceMatcher(http_client=pr.HttpClient(transport=transport)).match(paper)
        self.assertEqual(res.status, pr.STATUS_NOT_FOUND)
        self.assertEqual(res.status_label, "未找到公开代码")
        self.assertEqual(res.repo_url, "")
        self.assertIn("不排除", res.evidence_summary)
        self.assertEqual(res.hardware_info, "未知")

    def test_third_party_dependency_and_template_links_on_project_page_rejected(self) -> None:
        paper = _make_paper(
            title="Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding",
            arxiv_id="2611.36444",
            link="https://arxiv.org/abs/2611.36444",
            comment="Accepted at ICLR 2027. Project page: https://ncclab-sustech.github.io/BHA-project-page/",
        )
        proj_html = """
<html><head><script src="https://github.com/jdecked/twemoji"></script></head>
<body>
<h1>Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding</h1>
<p>We use pretrained CLIP teachers from <a href="https://github.com/mlfoundations/open_clip">OpenCLIP</a>.</p>
<footer>Template from <a href="https://github.com/nerfies/nerfies.github.io">Nerfies</a></footer>
</body></html>
"""
        open_clip_readme = "# OpenCLIP\nAn open source implementation of CLIP.\n@inproceedings{cherti2023reproducible, title={Reproducible scaling laws for contrastive language-image learning}, author={Cherti}, year={2023}\n}"
        twemoji_readme = "# Twemoji\nTwitter Emoji for Everyone."

        routes = {
            "https://ncclab-sustech.github.io/BHA-project-page/": _html_resp(
                "https://ncclab-sustech.github.io/BHA-project-page/", proj_html
            ),
            "https://api.github.com/repos/mlfoundations/open_clip": _json_resp(
                "https://api.github.com/repos/mlfoundations/open_clip",
                {
                    "name": "open_clip",
                    "full_name": "mlfoundations/open_clip",
                    "description": "An open source implementation of CLIP.",
                    "pushed_at": "2026-12-22T00:00:00Z",
                    "size": 50000,
                },
            ),
            "https://api.github.com/repos/mlfoundations/open_clip/readme": _json_resp(
                "https://api.github.com/repos/mlfoundations/open_clip/readme",
                {"encoding": "base64", "content": _b64(open_clip_readme)},
            ),
            "https://api.github.com/repos/mlfoundations/open_clip/contents": _json_resp(
                "https://api.github.com/repos/mlfoundations/open_clip/contents",
                [{"name": "src", "type": "dir"}],
            ),
            "https://api.github.com/repos/jdecked/twemoji": _json_resp(
                "https://api.github.com/repos/jdecked/twemoji",
                {
                    "name": "twemoji",
                    "full_name": "jdecked/twemoji",
                    "description": "Emoji for everyone.",
                    "pushed_at": "2026-06-01T00:00:00Z",
                    "size": 10000,
                },
            ),
            "https://api.github.com/repos/jdecked/twemoji/readme": _json_resp(
                "https://api.github.com/repos/jdecked/twemoji/readme",
                {"encoding": "base64", "content": _b64(twemoji_readme)},
            ),
            "https://api.github.com/repos/jdecked/twemoji/contents": _json_resp(
                "https://api.github.com/repos/jdecked/twemoji/contents",
                [{"name": "scripts", "type": "dir"}],
            ),
        }

        def transport(url: str, headers: dict[str, str], timeout: float) -> pr.HttpResponse:
            if url.startswith("https://api.github.com/search/repositories"):
                return _json_resp(url, {"items": []})
            return routes.get(url, pr.HttpResponse(404, b"", {}, url, error="http_404"))

        res = pr.PaperResourceMatcher(http_client=pr.HttpClient(transport=transport)).match(paper)
        self.assertEqual(res.status, pr.STATUS_NOT_FOUND)
        self.assertEqual(res.repo_url, "")
        self.assertEqual(res.project_page, "https://ncclab-sustech.github.io/BHA-project-page/")

    def test_needs_verification_for_404_paper_link(self) -> None:
        paper = _make_paper(comment="Code: https://github.com/alicechen/PrivateRepo")

        def transport(url: str, headers: dict[str, str], timeout: float) -> pr.HttpResponse:
            return pr.HttpResponse(404, b"", {}, url, error="http_404")

        res = pr.PaperResourceMatcher(http_client=pr.HttpClient(transport=transport)).match(paper)
        self.assertEqual(res.status, pr.STATUS_NEEDS_VERIFICATION)
        self.assertEqual(res.status_label, "待核实")
        self.assertIn("404", res.evidence_summary)

    def test_rate_limited_and_timeout_return_unavailable(self) -> None:
        paper = _make_paper()

        def rl_transport(url: str, headers: dict[str, str], timeout: float) -> pr.HttpResponse:
            if "api.github.com" in url:
                return pr.HttpResponse(
                    403,
                    b'{"message":"API rate limit exceeded"}',
                    {"x-ratelimit-remaining": "0"},
                    url,
                    error="http_403",
                    rate_limited=True,
                )
            return pr.HttpResponse(404, b"", {}, url, error="http_404")

        res_rl = pr.PaperResourceMatcher(http_client=pr.HttpClient(transport=rl_transport)).match(paper)
        self.assertEqual(res_rl.status, pr.STATUS_UNAVAILABLE)
        self.assertEqual(res_rl.status_label, "暂时无法核验")
        self.assertIn("限流", res_rl.evidence_summary)

        def to_transport(url: str, headers: dict[str, str], timeout: float) -> pr.HttpResponse:
            if "api.github.com" in url:
                return pr.HttpResponse(0, b"", {}, url, error="timeout", timed_out=True)
            return pr.HttpResponse(404, b"", {}, url, error="http_404")

        res_to = pr.PaperResourceMatcher(http_client=pr.HttpClient(transport=to_transport)).match(paper)
        self.assertEqual(res_to.status, pr.STATUS_UNAVAILABLE)
        self.assertIn("超时", res_to.evidence_summary)

    def test_url_security_and_host_scoped_token(self) -> None:
        self.assertFalse(pr.is_safe_public_url("http://127.0.0.1:8080/admin"))
        self.assertFalse(pr.is_safe_public_url("http://169.254.169.254/latest/meta-data/"))
        self.assertFalse(pr.is_safe_public_url("http://localhost/secret"))
        self.assertFalse(pr.is_safe_public_url("file:///etc/passwd"))
        self.assertTrue(pr.is_safe_public_url("https://github.com/owner/repo"))

        seen_headers: dict[str, dict[str, str]] = {}

        def transport(url: str, headers: dict[str, str], timeout: float) -> pr.HttpResponse:
            seen_headers[url] = dict(headers)
            return pr.HttpResponse(200, b"{}", {}, url)

        client = pr.HttpClient(github_token="ghp_dummy_secret_token", transport=transport)
        client.get("https://api.github.com/repos/a/b", github_api=True)
        client.get("https://example.org/page", github_api=True)
        self.assertIn("Authorization", seen_headers["https://api.github.com/repos/a/b"])
        self.assertNotIn("Authorization", seen_headers["https://example.org/page"])

    def test_resource_cache_ttl_and_unavailable_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = pathlib.Path(tmp) / "paper_resources_cache.json"
            cache = pr.ResourceCache(cache_path)
            now = datetime.datetime(2026, 12, 24, 10, 0, tzinfo=datetime.timezone.utc)
            fresh_ts = now.strftime("%Y-%m-%dT%H:%M:%SZ")
            old_ts = (now - datetime.timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%SZ")

            cache.put("arxiv:1", pr.ResourceMatch(status=pr.STATUS_AUTHOR, repo_url="https://github.com/a/b", checked_at=fresh_ts))
            cache.put("arxiv:2", pr.ResourceMatch(status=pr.STATUS_NOT_FOUND, checked_at=old_ts))
            cache.put("arxiv:3", pr.ResourceMatch(status=pr.STATUS_UNAVAILABLE, checked_at=fresh_ts))
            cache.save()

            reloaded = pr.ResourceCache(cache_path)
            self.assertIsNotNone(reloaded.get("arxiv:1", now=now))
            self.assertIsNone(reloaded.get("arxiv:2", now=now))  # > 2 days expired
            self.assertIsNone(reloaded.get("arxiv:3", now=now))  # unavailable TTL == 0


class DigestPipelineTests(unittest.TestCase):
    def test_dedup_smtp_failure_retry_and_secret_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seen_path = pathlib.Path(tmp) / "papers.json"
            res_cache_path = pathlib.Path(tmp) / "paper_resources_cache.json"

            p1 = _make_paper(
                title="NeuroBridge: Cross-Subject fMRI Visual Decoding with Few-Shot Alignment",
                arxiv_id="2611.01234",
                link="https://arxiv.org/abs/2611.01234",
                comment="Code: https://github.com/alicechen/NeuroBridge",
            )
            p2 = _make_paper(
                title="DeID-Aligner: fine-grained brain-vision semantic alignment for cross-subject visual decoding from limited fMRI data",
                arxiv_id="",
                doi="10.1016/j.neuroimage.2026.122268",
                link="https://europepmc.org/article/MED/42815657",
                source="Europe PMC · NeuroImage",
                pdf_url="",
                is_open_access=False,
            )

            def mock_retrieve(today: datetime.date):
                return {
                    p1.norm_key: (1000, p1),
                    p2.norm_key: (990, p2),
                }

            def mock_deepseek(cands: list[pr.PaperMeta], api_key: str):
                # Deliberately return a duplicate id (0 twice) and an out-of-range id (99)
                return (
                    [
                        {"id": 0, "zh": "神经桥跨被试解码", "summary": "测试摘要1", "idea": "复现NSD跨被试"},
                        {"id": 0, "zh": "重复项", "summary": "不应重复", "idea": "忽略"},
                        {"id": 1, "zh": "去身份对齐解码", "summary": "测试摘要2", "idea": "对比MindAligner"},
                        {"id": 99, "zh": "越界项", "summary": "忽略", "idea": "忽略"},
                    ],
                    {"prompt_tokens": 1200, "completion_tokens": 350, "total_tokens": 1550},
                )

            class StubMatcher(pr.PaperResourceMatcher):
                def match(self, paper: pr.PaperMeta) -> pr.ResourceMatch:
                    if paper.arxiv_id == "2611.01234":
                        return pr.ResourceMatch(
                            status=pr.STATUS_AUTHOR,
                            repo_url="https://github.com/alicechen/NeuroBridge",
                            last_updated="2026-11-18",
                            evidence_summary="arXiv 备注明确给出该仓库链接。",
                            evidence_urls=[paper.link, "https://github.com/alicechen/NeuroBridge"],
                            weights_info="权重（公开下载）：https://huggingface.co/alicechen/neurobridge-nsd",
                            dataset_info="数据集：NSD 原始数据需签署协议后从官方 AWS S3 获取",
                            hardware_info="未知",
                            repro_hint="建议优先核对新被试适配脚本与 NSD 被试划分。",
                            checked_at="2026-12-24T00:00:00Z",
                        )
                    raise RuntimeError("simulated unexpected failure for paper 2")

            sent_messages: list[EmailMessage] = []

            def failing_smtp(msg: EmailMessage, addr: str, auth: str) -> None:
                raise smtplib.SMTPException("simulated SMTP 421")

            def ok_smtp(msg: EmailMessage, addr: str, auth: str) -> None:
                sent_messages.append(msg)

            old_env = {k: os.environ.get(k) for k in ("KEY", "QQ", "AUTH")}
            os.environ["KEY"] = "sk-secret-deepseek-key"
            os.environ["QQ"] = "123456789@qq.com"
            os.environ["AUTH"] = "secret-qq-smtp-auth"
            try:
                # Run 1: SMTP fails -> papers.json MUST NOT be written, single paper matcher crash MUST NOT abort
                with self.assertRaises(Exception):
                    pd.run_digest(
                        seen_path=seen_path,
                        resource_cache_path=res_cache_path,
                        today=datetime.date(2026, 12, 24),
                        retrieve_fn=mock_retrieve,
                        deepseek_fn=mock_deepseek,
                        matcher=StubMatcher(),
                        smtp_fn=failing_smtp,
                    )
                self.assertFalse(seen_path.exists())
                self.assertTrue(res_cache_path.exists())

                # Run 2: Retry succeeds -> email sent with both papers, logs do not leak secrets/email
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    result = pd.run_digest(
                        seen_path=seen_path,
                        resource_cache_path=res_cache_path,
                        today=datetime.date(2026, 12, 24),
                        retrieve_fn=mock_retrieve,
                        deepseek_fn=mock_deepseek,
                        matcher=StubMatcher(),
                        smtp_fn=ok_smtp,
                    )
                logs = buf.getvalue()
                self.assertNotIn("123456789@qq.com", logs)
                self.assertNotIn("sk-secret-deepseek-key", logs)
                self.assertNotIn("secret-qq-smtp-auth", logs)
                self.assertEqual(result["selected_count"], 2)
                self.assertTrue(result["sent"])
                self.assertEqual(len(sent_messages), 1)
                body = sent_messages[0].get_content()
                self.assertIn("复现资源", body)
                self.assertIn("代码归属　作者实现", body)
                self.assertIn("代码归属　暂时无法核验", body)
                self.assertIn("DeepSeek · 输入 1200 · 输出 350 · 总计 1550 tokens", body)
                self.assertTrue(seen_path.exists())
                saved_seen = json.loads(seen_path.read_text(encoding="utf-8"))
                self.assertIn(p1.norm_key, saved_seen)
                self.assertIn(p2.link, saved_seen)

                # Run 3: Same papers appear again -> skipped, no duplicate email!
                result3 = pd.run_digest(
                    seen_path=seen_path,
                    resource_cache_path=res_cache_path,
                    today=datetime.date(2026, 12, 24),
                    retrieve_fn=mock_retrieve,
                    deepseek_fn=mock_deepseek,
                    matcher=StubMatcher(),
                    smtp_fn=ok_smtp,
                )
                self.assertEqual(result3["candidate_count"], 0)
                self.assertFalse(result3["sent"])
                self.assertEqual(len(sent_messages), 1)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
