"""Code and reproducibility resource matcher for fMRI visual decoding papers.

API-first, metadata-verified, zero-third-party-dependency implementation designed
for GitHub Actions and local execution. External HTML/README content is treated
as untrusted data and never executed or forwarded credentials.
"""

from __future__ import annotations

import base64
import dataclasses
import datetime
import html as html_lib
import ipaddress
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Constants & status definitions
# ---------------------------------------------------------------------------

STATUS_AUTHOR = "author"
STATUS_AUTHOR_PLACEHOLDER = "author_placeholder"
STATUS_THIRD_PARTY = "third_party"
STATUS_NEEDS_VERIFICATION = "needs_verification"
STATUS_NOT_FOUND = "not_found"
STATUS_UNAVAILABLE = "unavailable"

STATUS_LABELS = {
    STATUS_AUTHOR: "作者实现",
    STATUS_AUTHOR_PLACEHOLDER: "作者实现（代码待发布）",
    STATUS_THIRD_PARTY: "第三方复现",
    STATUS_NEEDS_VERIFICATION: "待核实",
    STATUS_NOT_FOUND: "未找到公开代码",
    STATUS_UNAVAILABLE: "暂时无法核验",
}

CACHE_TTL_DAYS = {
    STATUS_AUTHOR: 14,
    STATUS_THIRD_PARTY: 14,
    STATUS_AUTHOR_PLACEHOLDER: 3,
    STATUS_NEEDS_VERIFICATION: 3,
    STATUS_NOT_FOUND: 2,
    STATUS_UNAVAILABLE: 0,  # Always retry transient failures
}

GITHUB_NON_REPO_FIRST_SEGMENTS = {
    "about",
    "account",
    "apps",
    "blog",
    "collections",
    "contact",
    "customer-stories",
    "enterprise",
    "events",
    "explore",
    "features",
    "gist",
    "issues",
    "join",
    "login",
    "marketplace",
    "new",
    "notifications",
    "orgs",
    "organizations",
    "pricing",
    "pulls",
    "readme",
    "search",
    "security",
    "settings",
    "site",
    "sponsors",
    "team",
    "topics",
    "trending",
    "users",
    "watch",
}

TITLE_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "based",
    "between",
    "by",
    "can",
    "for",
    "from",
    "in",
    "into",
    "is",
    "its",
    "of",
    "on",
    "or",
    "our",
    "over",
    "the",
    "their",
    "this",
    "through",
    "to",
    "toward",
    "towards",
    "under",
    "using",
    "via",
    "with",
    "without",
}

GENERIC_METHOD_PREFIXES = {
    "a",
    "an",
    "the",
    "towards",
    "toward",
    "learning",
    "improving",
    "improved",
    "rethinking",
    "exploring",
    "understanding",
    "benchmarking",
    "unifying",
    "unified",
    "bridging",
    "scaling",
    "beyond",
    "from",
    "on",
    "cross-subject",
    "cross",
    "multi-subject",
    "few-shot",
    "zero-shot",
    "high-resolution",
    "fmri",
    "visual",
    "brain",
    "neural",
    "image",
}

DOMAIN_TERMS_RE = re.compile(
    r"\b(?:fmri|mri|nsd|natural scenes dataset|bold5000|things-fmri|"
    r"visual decoding|image reconstruction|visual reconstruction|"
    r"brain decoding|neural decoding|mindeye|mindaligner|cortical|voxel|"
    r"functional alignment|cross[- ]subject)\b",
    re.IGNORECASE,
)

AWESOME_LIST_RE = re.compile(
    r"(?:^|[-_/])(?:awesome|paper[-_]?list|reading[-_]?list|survey|papers|curated)(?:$|[-_/])",
    re.IGNORECASE,
)

OFFICIAL_CLAIM_RE = re.compile(
    r"\b(?:official(?:\s+(?:pytorch|jax|tensorflow|code|source|implementation|repository|repo|release))*"
    r"\s+(?:implementation|repository|repo|code|codebase|release)|"
    r"this\s+is\s+the\s+official\s+(?:code|repo|repository|implementation)|"
    r"official\s+code\s+for|official\s+implementation\s+of|"
    r"official\s+repo(?:sitory)?\s+for|authors?'?\s+official)\b",
    re.IGNORECASE,
)

THIRD_PARTY_CLAIM_RE = re.compile(
    r"\b(?:unofficial|third[- ]party|re-?implementation|reproduction\s+of|"
    r"not\s+affiliated\s+with|independent\s+implementation|"
    r"unofficial\s+(?:pytorch|tensorflow|jax)?\s*(?:implementation|code|repo))\b",
    re.IGNORECASE,
)

PLACEHOLDER_PHRASE_RE = re.compile(
    r"(?:code\s+(?:is\s+)?coming\s+soon|coming\s+soon|will\s+be\s+released|"
    r"to\s+be\s+released|code\s+will\s+be\s+(?:made\s+)?(?:publicly\s+)?available|"
    r"upon\s+acceptance|after\s+acceptance|stay\s+tuned|"
    r"under\s+construction|release\s+soon|代码即将开源|代码待发布|即将开源)",
    re.IGNORECASE,
)

CODE_FILE_EXTENSIONS = {
    ".py",
    ".ipynb",
    ".sh",
    ".m",
    ".r",
    ".cpp",
    ".c",
    ".cu",
    ".jl",
    ".rs",
    ".ts",
    ".js",
}

CODE_DIR_NAMES = {
    "src",
    "code",
    "model",
    "models",
    "scripts",
    "script",
    "train",
    "training",
    "eval",
    "evaluation",
    "infer",
    "inference",
    "lib",
    "core",
    "modules",
    "utils",
    "experiments",
    "exp",
    "configs",
    "data_prep",
    "datasets",
    "notebooks",
}

DATASET_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "NSD (Natural Scenes Dataset)",
        re.compile(r"\b(?:natural scenes dataset|nsd)\b", re.IGNORECASE),
        "NSD 原始数据需签署协议后从官方 AWS S3 获取（https://naturalscenesdataset.org）",
    ),
    (
        "BOLD5000",
        re.compile(r"\bbold5000\b", re.IGNORECASE),
        "BOLD5000（公开，见 OpenNeuro / Figshare）",
    ),
    (
        "GOD (Generic Object Decoding)",
        re.compile(r"\b(?:generic object decoding|kamitani|god dataset)\b", re.IGNORECASE),
        "GOD / Kamitani 数据集（公开，见 Figshare / OpenNeuro）",
    ),
    (
        "THINGS-fMRI",
        re.compile(r"\bthings[- ]?fmri\b", re.IGNORECASE),
        "THINGS-fMRI（公开，见 OpenNeuro / Figshare）",
    ),
    (
        "NOD (Natural Object Dataset)",
        re.compile(r"\b(?:natural object dataset|\bnod\b(?=.*fmri|.*subject|.*visual))", re.IGNORECASE),
        "NOD（公开，见 OpenNeuro）",
    ),
    (
        "BMD (Bold Moments Dataset)",
        re.compile(r"\b(?:bold moments dataset|\bbmd\b(?=.*fmri|.*video|.*visual))", re.IGNORECASE),
        "BMD（见项目官网 / OpenNeuro）",
    ),
    (
        "HCP",
        re.compile(r"\b(?:human connectome project|hcp[- ]?7t)\b", re.IGNORECASE),
        "HCP（需注册并接受数据使用条款）",
    ),
]


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class PaperMeta:
    title: str
    abstract: str
    raw_abstract: str
    published: str
    link: str
    source: str
    norm_key: str
    arxiv_id: str = ""
    doi: str = ""
    pmid: str = ""
    pmcid: str = ""
    epmc_source: str = ""
    epmc_id: str = ""
    authors: list[str] = dataclasses.field(default_factory=list)
    comment: str = ""
    pdf_url: str = ""
    full_text_urls: list[dict[str, str]] = dataclasses.field(default_factory=list)
    is_open_access: bool = False
    extra_links: list[str] = dataclasses.field(default_factory=list)

    @property
    def cache_key(self) -> str:
        if self.doi:
            return f"doi:{self.doi.strip().lower()}"
        if self.arxiv_id:
            return f"arxiv:{self.arxiv_id.strip().lower()}"
        return f"title:{self.norm_key}"


@dataclasses.dataclass
class HttpResponse:
    status: int
    body: bytes
    headers: dict[str, str]
    final_url: str
    error: str = ""
    rate_limited: bool = False
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300 and not self.error

    def text(self, max_chars: int = 120_000) -> str:
        return self.body.decode("utf-8", errors="replace")[:max_chars]

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8", errors="replace"))


@dataclasses.dataclass
class ResourceMatch:
    status: str
    repo_url: str = ""
    last_updated: str = ""
    license_name: str = ""
    is_placeholder: bool = False
    evidence_summary: str = ""
    evidence_urls: list[str] = dataclasses.field(default_factory=list)
    weights_info: str = "未知"
    dataset_info: str = "未知"
    project_page: str = ""
    open_pdf: str = ""
    hardware_info: str = "未知"
    repro_hint: str = ""
    doubt_note: str = ""
    checked_at: str = ""

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResourceMatch":
        fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in fields}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# Security & Safe HTTP client
# ---------------------------------------------------------------------------

_FAKEIP_NET = ipaddress.ip_network("198.18.0.0/15")


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address, *, allow_fakeip: bool = False) -> bool:
    if allow_fakeip and isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _FAKEIP_NET:
        return False
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def is_safe_public_url(raw_url: str, resolve_dns: bool = False) -> bool:
    """Validate that a URL is http(s) and does not point to local/private hosts."""
    try:
        parsed = urllib.parse.urlparse(raw_url.strip())
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower()
    if (
        not host
        or host in ("localhost", "localhost.localdomain")
        or host.endswith(".local")
        or host.endswith(".internal")
    ):
        return False
    # Check direct IP literal (always strict)
    try:
        ip_obj = ipaddress.ip_address(host)
        return not _is_blocked_ip(ip_obj, allow_fakeip=False)
    except ValueError:
        pass
    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, None)
            for info in infos:
                ip_str = info[4][0]
                ip_obj = ipaddress.ip_address(ip_str)
                if _is_blocked_ip(ip_obj, allow_fakeip=True):
                    return False
        except OSError:
            # DNS failure will be handled by HTTP client request error
            pass
    return True


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization on cross-host redirects and block unsafe targets."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        if not is_safe_public_url(resolved, resolve_dns=True):
            raise urllib.error.URLError(f"Blocked unsafe redirect target: {resolved}")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
            new_host = (urllib.parse.urlparse(new_req.full_url).hostname or "").lower()
            if old_host != new_host:
                for key in list(new_req.headers.keys()):
                    if key.lower() == "authorization":
                        del new_req.headers[key]
                for key in list(new_req.unredirected_hdrs.keys()):
                    if key.lower() == "authorization":
                        del new_req.unredirected_hdrs[key]
        return new_req


class HttpClient:
    """Bounded, timeout-safe HTTP client with GitHub host-scoped auth."""

    def __init__(
        self,
        github_token: str = "",
        default_timeout: float = 12.0,
        max_bytes: int = 512 * 1024,
        max_retries: int = 1,
        user_agent: str = "Horizon-Papers-Matcher/1.0",
        transport: Callable[[str, dict[str, str], float], HttpResponse] | None = None,
    ) -> None:
        self.github_token = github_token.strip()
        self.default_timeout = default_timeout
        self.max_bytes = max_bytes
        self.max_retries = max_retries
        self.user_agent = user_agent
        self._transport = transport
        self._opener = urllib.request.build_opener(_SafeRedirectHandler())

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        github_api: bool = False,
        max_bytes: int | None = None,
    ) -> HttpResponse:
        if not is_safe_public_url(url, resolve_dns=(self._transport is None)):
            return HttpResponse(0, b"", {}, url, error="unsafe_url")

        req_headers = {"User-Agent": self.user_agent}
        if headers:
            req_headers.update(headers)
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        if github_api and host == "api.github.com":
            req_headers.setdefault("Accept", "application/vnd.github+json")
            req_headers.setdefault("X-GitHub-Api-Version", "2022-11-28")
            if self.github_token:
                req_headers["Authorization"] = f"Bearer {self.github_token}"

        eff_timeout = timeout if timeout is not None else self.default_timeout
        eff_max_bytes = max_bytes if max_bytes is not None else self.max_bytes

        if self._transport is not None:
            return self._transport(url, req_headers, eff_timeout)

        last_resp = HttpResponse(0, b"", {}, url, error="unknown")
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, headers=req_headers, method="GET")
            try:
                with self._opener.open(req, timeout=eff_timeout) as resp:
                    body = resp.read(eff_max_bytes + 1)[:eff_max_bytes]
                    hdrs = {k.lower(): v for k, v in resp.headers.items()}
                    return HttpResponse(
                        status=getattr(resp, "status", 200),
                        body=body,
                        headers=hdrs,
                        final_url=resp.geturl(),
                    )
            except urllib.error.HTTPError as exc:
                hdrs = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
                body = b""
                try:
                    body = exc.read(8192)
                except Exception:
                    pass
                is_rl = exc.code == 429 or (
                    exc.code == 403
                    and (
                        hdrs.get("x-ratelimit-remaining") == "0"
                        or b"rate limit" in body.lower()
                        or b"secondary rate limit" in body.lower()
                    )
                )
                last_resp = HttpResponse(
                    status=exc.code,
                    body=body,
                    headers=hdrs,
                    final_url=url,
                    error=f"http_{exc.code}",
                    rate_limited=is_rl,
                )
                if exc.code >= 500 and attempt < self.max_retries:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                return last_resp
            except (TimeoutError, socket.timeout) as exc:
                last_resp = HttpResponse(
                    status=0,
                    body=b"",
                    headers={},
                    final_url=url,
                    error=f"timeout:{exc}",
                    timed_out=True,
                )
                if attempt < self.max_retries:
                    time.sleep(0.5)
                    continue
                return last_resp
            except urllib.error.URLError as exc:
                reason = exc.reason
                is_timeout = isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).lower()
                last_resp = HttpResponse(
                    status=0,
                    body=b"",
                    headers={},
                    final_url=url,
                    error=f"url_error:{str(reason)[:120]}",
                    timed_out=is_timeout,
                )
                if attempt < self.max_retries:
                    time.sleep(0.5)
                    continue
                return last_resp
            except Exception as exc:
                return HttpResponse(0, b"", {}, url, error=f"error:{str(exc)[:120]}")
        return last_resp


# ---------------------------------------------------------------------------
# Text & URL parsing helpers
# ---------------------------------------------------------------------------

URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\},;]+", re.IGNORECASE)


def clean_url(raw: str) -> str:
    url = html_lib.unescape(raw.strip())
    # Strip common trailing punctuation from prose/markdown
    while url and url[-1] in ".,;:!?)>]}\"'`":
        if url[-1] == ")" and url.count("(") >= url.count(")"):
            break
        url = url[:-1]
    return url


def extract_urls(text: str) -> list[str]:
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for match in URL_RE.findall(text):
        u = clean_url(match)
        if u and u not in seen and is_safe_public_url(u, resolve_dns=False):
            seen.add(u)
            found.append(u)
    return found


def normalize_github_repo(url: str) -> tuple[str, str] | None:
    """Return (owner, repo) if URL points to a GitHub repository, else None."""
    try:
        parsed = urllib.parse.urlparse(clean_url(url))
    except Exception:
        return None
    host = (parsed.hostname or "").lower()
    if host not in ("github.com", "www.github.com"):
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        return None
    owner, repo = parts[0], parts[1]
    if owner.lower() in GITHUB_NON_REPO_FIRST_SEGMENTS:
        return None
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo or repo.startswith("."):
        return None
    if not re.match(r"^[A-Za-z0-9_.-]+$", owner) or not re.match(r"^[A-Za-z0-9_.-]+$", repo):
        return None
    return owner, repo


def canonical_github_url(owner: str, repo: str) -> str:
    return f"https://github.com/{owner}/{repo}"


def extract_github_repos(text: str) -> list[tuple[str, str]]:
    repos: list[tuple[str, str]] = []
    seen: set[str] = set()
    for url in extract_urls(text):
        parsed = normalize_github_repo(url)
        if parsed:
            key = f"{parsed[0].lower()}/{parsed[1].lower()}"
            if key not in seen:
                seen.add(key)
                repos.append(parsed)
    return repos


def is_candidate_project_page(url: str) -> bool:
    """Heuristically identify author project pages (e.g., *.github.io, lab sites)."""
    try:
        parsed = urllib.parse.urlparse(url)
    except Exception:
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    skip_hosts = (
        "arxiv.org",
        "doi.org",
        "dx.doi.org",
        "europepmc.org",
        "ncbi.nlm.nih.gov",
        "pubmed.ncbi.nlm.nih.gov",
        "pmc.ncbi.nlm.nih.gov",
        "github.com",
        "www.github.com",
        "raw.githubusercontent.com",
        "huggingface.co",
        "creativecommons.org",
        "orcid.org",
        "scholar.google.com",
        "twitter.com",
        "x.com",
        "youtube.com",
        "youtu.be",
        "linkedin.com",
        "shields.io",
        "img.shields.io",
        "zenodo.org",
        "osf.io",
        "figshare.com",
        "openneuro.org",
        "naturalscenesdataset.org",
        "sciencedirect.com",
        "springer.com",
        "nature.com",
        "ieee.org",
        "ieeexplore.ieee.org",
        "dl.acm.org",
        "openreview.net",
        "proceedings.mlr.press",
        "aclanthology.org",
        "biorxiv.org",
        "medrxiv.org",
        "w3.org",
        "schema.org",
    )
    if any(host == h or host.endswith("." + h) for h in skip_hosts):
        return False
    if parsed.path.lower().endswith((".pdf", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".zip", ".tar.gz", ".css", ".js")):
        return False
    if host.endswith(".github.io") or host.endswith(".pages.dev") or host.endswith(".vercel.app") or host.endswith(".netlify.app"):
        return True
    if "sites.google.com" in host:
        return True
    # Academic / lab project pages explicitly mentioned in paper abstract/comment
    return True


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (text or "").lower())).strip()


def significant_title_tokens(title: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", (title or "").lower())
    return [t for t in tokens if len(t) >= 3 and t not in TITLE_STOPWORDS]


def extract_method_name(title: str) -> str:
    """Extract a distinctive method/model acronym from a paper title, if present."""
    clean = (title or "").strip()
    if not clean:
        return ""
    # Pattern 1: "MethodName: Rest of title" or "MethodName — Rest"
    m = re.match(r"^([A-Za-z][A-Za-z0-9\-+_.]{2,28})\s*[:\-–—]\s+", clean)
    if m:
        cand = m.group(1).strip()
        if cand.lower() not in GENERIC_METHOD_PREFIXES and len(cand) >= 4:
            # Prefer mixed-case, hyphenated, or contains digit, or all-caps acronym
            if (
                "-" in cand
                or any(ch.isdigit() for ch in cand)
                or re.search(r"[a-z][A-Z]", cand)
                or cand.isupper()
                or len(cand) >= 5
            ):
                return cand
    # Pattern 2: parenthesized acronym like "... (MindEye2)"
    m2 = re.search(r"\(([A-Za-z][A-Za-z0-9\-]{3,20})\)", clean)
    if m2:
        cand = m2.group(1).strip()
        if cand.lower() not in GENERIC_METHOD_PREFIXES and cand.lower() not in ("fmri", "nsd", "bold", "eeg", "meg"):
            return cand
    return ""


def extract_author_surnames(authors: list[str]) -> list[str]:
    """Extract normalized lowercase author surnames from arXiv or Europe PMC formats."""
    surnames: list[str] = []
    seen: set[str] = set()
    for raw in authors:
        name = (raw or "").strip().rstrip(".")
        if not name:
            continue
        # Europe PMC format: "Yin X" or "Gan JQ" (LastName Initials)
        parts = name.split()
        if len(parts) == 2 and parts[1].isupper() and len(parts[1]) <= 3:
            surname = parts[0]
        elif "," in name:
            surname = name.split(",", 1)[0].strip()
        else:
            surname = parts[-1]
        norm = re.sub(r"[^a-z]", "", surname.lower())
        if len(norm) >= 2 and norm not in seen:
            seen.add(norm)
            surnames.append(norm)
    return surnames


def strip_non_content_html(html_text: str) -> str:
    """Remove scripts, styles, head, and footer boilerplate before URL scanning."""
    cleaned = re.sub(r"(?is)<(script|style|head|footer|nav)[^>]*>.*?</\1>", " ", html_text)
    return cleaned


def extract_abstract_acronym(raw_abstract: str) -> str:
    """Extract a method acronym introduced in the abstract (e.g., 'we propose BIRD')."""
    if not raw_abstract:
        return ""
    patterns = [
        r"\b(?:propose|introduce|present|develop|design)\s+(?:a\s+[\w\-\s]{0,40}?\s+(?:framework|method|model|approach|system)\s*,?\s*(?:named|called)\s+)?([A-Z][A-Za-z0-9\-]{2,18})\b",
        r"\(([A-Z][A-Z0-9\-]{2,15})\)",
    ]
    skip = {"FMRI", "MRI", "NSD", "EEG", "MEG", "CLIP", "BOLD", "ROI", "SOTA", "HCP", "GOD", "NOD", "BMD", "LLM", "VLM", "CNN", "MLP", "VAE", "GAN"}
    for pat in patterns:
        for m in re.finditer(pat, raw_abstract):
            cand = m.group(1).strip()
            if cand.upper() not in skip and (cand.isupper() or re.search(r"[a-z][A-Z]", cand) or "-" in cand):
                return cand
    return ""


def strip_html(html_text: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html_text)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    return re.sub(r"\s+", " ", html_lib.unescape(cleaned)).strip()


def split_readme_main_and_refs(readme: str) -> tuple[str, str]:
    """Separate main README sections from References / Acknowledgements sections."""
    lines = readme.splitlines()
    main_lines: list[str] = []
    ref_lines: list[str] = []
    in_refs = False
    ref_heading_re = re.compile(
        r"^\s*#{1,4}\s*(?:references?|acknowledg(?:e)?ments?|related\s+work|baseline|comparison|credits?)\b",
        re.IGNORECASE,
    )
    any_heading_re = re.compile(r"^\s*#{1,4}\s+\S")
    for line in lines:
        if ref_heading_re.match(line):
            in_refs = True
            ref_lines.append(line)
            continue
        if in_refs and any_heading_re.match(line):
            # Another top-level section like ## Citation or ## License resumes main
            if re.match(r"^\s*#{1,4}\s*(?:citation|bibtex|license|contact|todo|install|usage|train|eval|model|weight|data)", line, re.IGNORECASE):
                in_refs = False
        if in_refs:
            ref_lines.append(line)
        else:
            main_lines.append(line)
    return "\n".join(main_lines), "\n".join(ref_lines)


def title_overlap_ratio(paper_title: str, text: str) -> float:
    tokens = significant_title_tokens(paper_title)
    if not tokens:
        return 0.0
    norm_paper = normalize_text(paper_title)
    norm_text = normalize_text(text)
    if norm_paper and len(norm_paper) >= 18 and norm_paper in norm_text:
        return 1.0
    text_tokens = set(re.findall(r"[a-z0-9]+", norm_text))
    hits = sum(1 for t in tokens if t in text_tokens)
    return hits / len(tokens)


def extract_bibtex_blocks(readme: str) -> list[str]:
    return re.findall(r"@\w+\s*\{[\s\S]{20,1800}?\n\s*\}", readme)


def check_repo_belongs_to_different_paper(paper: PaperMeta, readme_main: str, description: str) -> bool:
    """Detect when a repo's primary title/arXiv/BibTeX clearly describes a DIFFERENT paper."""
    header = (description or "") + "\n" + readme_main[:1500]
    # Check if header explicitly cites a different arXiv ID while NOT mentioning our arXiv ID
    arxiv_ids_in_header = set(re.findall(r"(?:arxiv\.org/(?:abs|pdf)/|arxiv[:\s]+)(\d{4}\.\d{4,5})", header, re.IGNORECASE))
    if paper.arxiv_id:
        our_id = paper.arxiv_id.lower()
        if arxiv_ids_in_header and our_id not in arxiv_ids_in_header:
            if title_overlap_ratio(paper.title, header) < 0.75:
                return True
    # Check BibTeX blocks: only flag as different paper if BibTeX exists and NONE match our paper
    bibs = extract_bibtex_blocks(readme_main)
    if bibs:
        any_bib_matches = False
        has_foreign_bib = False
        for bib in bibs:
            m = re.search(r"title\s*=\s*[\{\"]([^\}\"]{15,300})[\}\"]", bib, re.IGNORECASE)
            bib_matches_id = bool(
                (paper.arxiv_id and paper.arxiv_id.lower() in bib.lower())
                or (paper.doi and paper.doi.lower() in bib.lower())
            )
            bib_matches_title = bool(m and title_overlap_ratio(paper.title, m.group(1)) >= 0.65)
            if bib_matches_id or bib_matches_title:
                any_bib_matches = True
                break
            if m and title_overlap_ratio(paper.title, m.group(1)) < 0.45:
                has_foreign_bib = True
        if has_foreign_bib and not any_bib_matches and title_overlap_ratio(paper.title, header) < 0.65:
            return True
    return False


# ---------------------------------------------------------------------------
# Factual resource extraction (weights, datasets, GPU/VRAM, scripts)
# ---------------------------------------------------------------------------

def extract_weights_info(readme: str, extra_urls: list[str], releases: list[dict[str, Any]]) -> str:
    urls = extract_urls(readme) + list(extra_urls)
    weight_links: list[str] = []
    seen: set[str] = set()

    def _add(u: str) -> None:
        if u not in seen:
            seen.add(u)
            weight_links.append(u)

    # Check Hugging Face model links (and HF dataset repos explicitly hosting checkpoints/weights)
    for u in urls:
        parsed = urllib.parse.urlparse(u)
        host = (parsed.hostname or "").lower()
        path = parsed.path.strip("/")
        if host == "huggingface.co" and path:
            first = path.split("/")[0].lower()
            if first not in ("datasets", "papers", "spaces", "docs", "blog", "models") and "/" in path:
                _add(u)
            elif first == "datasets":
                idx = readme.find(u)
                ctx = readme[max(0, idx - 220): idx + len(u) + 220] if idx >= 0 else ""
                if re.search(r"(?:checkpoint|weight|pretrained|train_logs|ckpt|safetensors|model\s+weight)", path + " " + ctx, re.IGNORECASE):
                    _add(u)
        elif any(h in host for h in ("zenodo.org", "osf.io", "figshare.com")):
            # Check context in README for weights/checkpoint
            if re.search(r"(?:checkpoint|weight|pretrained|model)", readme, re.IGNORECASE):
                _add(u)
        elif any(h in host for h in ("drive.google.com", "dropbox.com", "box.com", "1drv.ms", "onedrive.live.com")):
            # Only include cloud drive links if README mentions checkpoints/weights nearby
            idx = readme.find(u)
            ctx = readme[max(0, idx - 200): idx + len(u) + 200] if idx >= 0 else ""
            if re.search(r"(?:checkpoint|weight|pretrained|ckpt|pth|safetensors|model)", ctx, re.IGNORECASE):
                _add(u)

    # Check GitHub releases with model assets
    for rel in releases:
        rel_url = rel.get("html_url") or ""
        assets = rel.get("assets") or []
        for asset in assets:
            name = (asset.get("name") or "").lower()
            if name.endswith((".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".onnx", ".zip", ".tar.gz")):
                if rel_url:
                    _add(rel_url)
                break

    # Detect gated / request-only / coming-soon weight wording
    request_only = bool(
        re.search(
            r"(?:weights?|checkpoints?|pretrained\s+models?).{0,80}(?:upon\s+request|by\s+request|apply\s+for\s+access|gated|fill\s+out\s+a?\s*form)",
            readme,
            re.IGNORECASE | re.DOTALL,
        )
    )
    coming_soon = bool(
        re.search(
            r"(?:weights?|checkpoints?|pretrained\s+models?).{0,80}(?:coming\s+soon|will\s+be\s+released|to\s+be\s+released|待发布)",
            readme,
            re.IGNORECASE | re.DOTALL,
        )
    )

    if weight_links:
        access_note = "需申请访问" if request_only else "公开下载"
        return f"权重（{access_note}）：" + " 、 ".join(weight_links[:2])
    if request_only:
        return "权重：需申请访问（README 未附直链）"
    if coming_soon:
        return "权重：待发布"
    return "权重：未知"


def extract_dataset_info(paper: PaperMeta, readme: str, extra_urls: list[str]) -> tuple[str, list[str]]:
    combined = f"{paper.title}\n{paper.raw_abstract}\n{readme}"
    matched_names: list[str] = []
    notes: list[str] = []
    for name, pat, access_note in DATASET_PATTERNS:
        if pat.search(combined):
            matched_names.append(name)
            notes.append(access_note)

    # Look for explicit Hugging Face dataset / OpenNeuro / NSD / Zenodo dataset links in README
    ds_links: list[str] = []
    seen: set[str] = set()
    for u in extract_urls(readme) + list(extra_urls):
        parsed = urllib.parse.urlparse(u)
        host = (parsed.hostname or "").lower()
        path = parsed.path.lower()
        if (
            (host == "huggingface.co" and path.startswith("/datasets/"))
            or "openneuro.org" in host
            or "naturalscenesdataset.org" in host
        ):
            if u not in seen:
                seen.add(u)
                ds_links.append(u)

    if not matched_names and not ds_links:
        return "数据集：未知", []

    parts: list[str] = []
    if notes:
        parts.append("；".join(notes[:2]))
    if ds_links:
        parts.append("链接：" + " 、 ".join(ds_links[:2]))
    return "数据集：" + "；".join(parts), matched_names


def extract_hardware_info(readme: str) -> str:
    """Extract GPU/VRAM specs ONLY when explicitly documented in README, distinguishing train vs infer."""
    if not readme:
        return "未知"
    train_specs: list[str] = []
    infer_specs: list[str] = []
    general_specs: list[str] = []

    gpu_pat = re.compile(
        r"(?:\b\d+\s*[x×]\s*)?"
        r"(?:NVIDIA\s+)?(?:A100|H100|H200|V100|A6000|A40|L40S?|RTX\s*(?:2080\s*Ti|3090|4090|4080|5090)|Titan\s*RTX|T4)"
        r"(?:\s*\(?[0-9]{1,3}\s*GB\)?)?"
        r"|\b\d{1,3}\s*GB\s*(?:VRAM|GPU\s*memory|显存|of\s+GPU)",
        re.IGNORECASE,
    )

    for line in readme.splitlines():
        clean_line = line.strip()
        if not clean_line or len(clean_line) > 500:
            continue
        clauses = re.split(r"[;；]|\.\s+", clean_line)
        for clause in clauses:
            c = clause.strip()
            if not c:
                continue
            matches = [m.group(0).strip() for m in gpu_pat.finditer(c)]
            if not matches:
                continue
            spec_str = ", ".join(dict.fromkeys(matches))
            low = c.lower()
            is_train = bool(re.search(r"\b(?:train|training|fine[- ]?tun|pretrain)\b", low))
            is_infer = bool(re.search(r"\b(?:infer|inference|eval|evaluation|test|testing|reconstruct)\b", low))
            if is_train and not is_infer:
                if spec_str not in train_specs:
                    train_specs.append(spec_str)
            elif is_infer and not is_train:
                if spec_str not in infer_specs:
                    infer_specs.append(spec_str)
            else:
                if spec_str not in general_specs:
                    general_specs.append(spec_str)

    parts: list[str] = []
    if train_specs:
        parts.append(f"训练 {train_specs[0]}")
    if infer_specs:
        parts.append(f"推理 {infer_specs[0]}")
    if not parts and general_specs:
        parts.append(f"文档提及 {general_specs[0]}（未区分训练/推理）")
    return "；".join(parts) if parts else "未知"


def build_repro_hint(
    paper: PaperMeta,
    status: str,
    is_placeholder: bool,
    readme: str,
    root_entries: list[str],
    dataset_names: list[str],
    weights_info: str,
    hardware_info: str,
) -> str:
    """Generate a single factual, evidence-based reproducibility hint without speculation."""
    if status == STATUS_UNAVAILABLE:
        return "本次外部代码源受限流或超时影响未能核验，建议先打开原文链接确认是否附带代码仓库与数据说明。"
    if status == STATUS_NOT_FOUND:
        if any("NSD" in d for d in dataset_names):
            return "未检出公开代码；论文使用 NSD 数据集，复现前需先核对原文补充材料及与 MindEye2/MindAligner 的被试划分是否一致。"
        return "未检出公开代码，复现前需先核对原文补充材料或联系作者确认预处理流程、被试划分与评估协议。"
    if status == STATUS_NEEDS_VERIFICATION:
        return "候选仓库与本论文的归属尚未完全证实，复现前请先核对仓库 README 与原文方法/作者是否一致。"
    if is_placeholder:
        return "作者仓库目前为占位状态（代码待发布），建议先跟踪仓库提交并核对原文实验划分与预处理细节。"

    hints: list[str] = []
    combined_low = f"{paper.title}\n{paper.raw_abstract}\n{readme}".lower()
    entries_low = " ".join(e.lower() for e in root_entries)

    # Check NSD + MindEye2 / MindAligner comparison cues
    mentions_nsd = any("NSD" in d for d in dataset_names)
    mentions_baseline = bool(re.search(r"mindeye2?|mindaligner", combined_low))
    has_adapt_cue = bool(
        re.search(r"(?:adapt|finetun|fine_tun|new.?subject|cross.?subject|subj0?\d)", readme.lower() + " " + entries_low)
    )
    has_train_or_eval = bool(re.search(r"(?:train|eval|infer|reconstruct)", entries_low))

    if mentions_nsd:
        if mentions_baseline:
            hints.append("使用 NSD 且涉及 MindEye/MindAligner 体系，建议优先确认是否提供相同被试划分及新被试适配脚本")
        else:
            hints.append("使用 NSD 数据集（需先完成官方数据协议与预处理），复现前请确认被试划分与对比基线设置")
    if has_adapt_cue:
        hints.append("仓库/文档提及跨被试或微调适配，建议先核对新被试所需数据量与入口脚本")
    elif not has_train_or_eval and root_entries:
        hints.append("仓库根目录未见明显的训练/推理脚本命名，需进入子目录核对完整运行入口")

    missing: list[str] = []
    if "未知" in weights_info or "待发布" in weights_info:
        missing.append("预训练权重")
    if hardware_info == "未知":
        missing.append("显存/硬件配置")
    if missing:
        hints.append(f"公开文档未明确说明{'与'.join(missing)}")

    if not hints:
        return "建议先按仓库 README 核对环境依赖、数据预处理路径及被试划分。"
    return "；".join(hints[:2]) + "。"


# ---------------------------------------------------------------------------
# Candidate discovery & verification
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class _CandidateRepo:
    owner: str
    repo: str
    sources: list[tuple[str, str]] = dataclasses.field(default_factory=list)  # (label, url)
    explicit_in_paper: bool = False
    from_project_page: bool = False

    @property
    def key(self) -> str:
        return f"{self.owner.lower()}/{self.repo.lower()}"

    @property
    def url(self) -> str:
        return canonical_github_url(self.owner, self.repo)


@dataclasses.dataclass
class _EvaluatedRepo:
    candidate: _CandidateRepo
    status: str
    score: int
    last_updated: str = ""
    license_name: str = ""
    is_placeholder: bool = False
    readme: str = ""
    root_entries: list[str] = dataclasses.field(default_factory=list)
    releases: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    homepage: str = ""
    evidence_summary: str = ""
    evidence_urls: list[str] = dataclasses.field(default_factory=list)
    doubt_note: str = ""


class PaperResourceMatcher:
    """API-first paper code & reproduction resource matcher."""

    def __init__(
        self,
        http_client: HttpClient | None = None,
        per_paper_budget_sec: float = 45.0,
    ) -> None:
        self.http = http_client or HttpClient(github_token=os.environ.get("GITHUB_TOKEN", ""))
        self.per_paper_budget_sec = per_paper_budget_sec

    def match(self, paper: PaperMeta) -> ResourceMatch:
        started = time.monotonic()
        checked_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        candidates: dict[str, _CandidateRepo] = {}
        project_pages: list[tuple[str, str]] = []  # (url, origin_label)
        extra_resource_urls: list[str] = []
        open_pdf = paper.pdf_url or ""
        service_errors: list[str] = []
        github_search_attempted = False
        github_search_succeeded = False

        def budget_left() -> float:
            return self.per_paper_budget_sec - (time.monotonic() - started)

        def add_candidate(owner: str, repo: str, source_label: str, source_url: str, *, explicit: bool = False, from_project: bool = False) -> None:
            key = f"{owner.lower()}/{repo.lower()}"
            if key not in candidates:
                candidates[key] = _CandidateRepo(owner=owner, repo=repo)
            cand = candidates[key]
            if (source_label, source_url) not in cand.sources:
                cand.sources.append((source_label, source_url))
            if explicit:
                cand.explicit_in_paper = True
            if from_project:
                cand.from_project_page = True

        def scan_text_for_links(text: str, source_label: str, source_url: str, *, explicit: bool = False, allow_project_pages: bool = True) -> None:
            if not text:
                return
            for u in extract_urls(text):
                gh = normalize_github_repo(u)
                if gh:
                    add_candidate(gh[0], gh[1], source_label, source_url, explicit=explicit)
                elif "huggingface.co" in u or "zenodo.org" in u or "osf.io" in u or "openneuro.org" in u:
                    if u not in extra_resource_urls:
                        extra_resource_urls.append(u)
                elif allow_project_pages and is_candidate_project_page(u):
                    if not any(existing == u for existing, _ in project_pages):
                        project_pages.append((u, source_label))

        # ------------------------------------------------------------------
        # Stage 1: Paper metadata itself (abstract, arXiv comment, Europe PMC)
        # ------------------------------------------------------------------
        scan_text_for_links(paper.raw_abstract, "论文摘要", paper.link, explicit=True)
        if paper.comment:
            scan_text_for_links(paper.comment, "arXiv 备注", paper.link, explicit=True)
        for ft in paper.full_text_urls:
            ft_url = ft.get("url") or ""
            avail = (ft.get("availabilityCode") or "").upper()
            doc_style = (ft.get("documentStyle") or "").lower()
            if ft_url and avail in ("OA", "F") and doc_style == "pdf" and not open_pdf:
                open_pdf = ft_url
            if ft_url:
                gh = normalize_github_repo(ft_url)
                if gh:
                    add_candidate(gh[0], gh[1], "Europe PMC 全文链接", paper.link, explicit=True)

        # ------------------------------------------------------------------
        # Stage 2: arXiv page, HF Papers API, Europe PMC / OpenAlex metadata
        # ------------------------------------------------------------------
        arxiv_id = paper.arxiv_id
        if arxiv_id and budget_left() > 8:
            if not open_pdf:
                open_pdf = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            # 2a. Hugging Face Papers public JSON API
            hf_url = f"https://huggingface.co/api/papers/{urllib.parse.quote(arxiv_id)}"
            hf_resp = self.http.get(hf_url, timeout=min(10.0, budget_left()))
            if hf_resp.ok:
                try:
                    hf_data = hf_resp.json()
                    gh_repo = hf_data.get("githubRepo") or ""
                    if gh_repo:
                        gh = normalize_github_repo(gh_repo)
                        if gh:
                            add_candidate(gh[0], gh[1], "Hugging Face Papers", f"https://huggingface.co/papers/{arxiv_id}", explicit=False)
                    proj = hf_data.get("projectPage") or ""
                    if proj and is_candidate_project_page(proj):
                        if not any(existing == proj for existing, _ in project_pages):
                            project_pages.append((proj, "Hugging Face Papers"))
                except Exception:
                    pass

            # 2b. arXiv abs page (may include updated comments/code links not in API summary)
            if not candidates and budget_left() > 8:
                abs_url = f"https://arxiv.org/abs/{arxiv_id}"
                abs_resp = self.http.get(abs_url, timeout=min(10.0, budget_left()), max_bytes=256 * 1024)
                if abs_resp.ok:
                    abs_html = abs_resp.text()
                    # Focus on abstract + comments table area to avoid footer/sidebar links
                    abs_block_matches = re.findall(
                        r"(?is)(?:<blockquote class=\"abstract[^>]*>.*?</blockquote>|<td class=\"tablecell comments[^>]*>.*?</td>)",
                        abs_html,
                    )
                    focused_html = "\n".join(abs_block_matches)
                    scan_text_for_links(focused_html, "arXiv 原文页", abs_url, explicit=True)

            # 2c. arXiv HTML paper intro (first 120KB) if still no explicit repo
            if not candidates and budget_left() > 8:
                html_url = f"https://arxiv.org/html/{arxiv_id}"
                html_resp = self.http.get(html_url, timeout=min(10.0, budget_left()), max_bytes=120 * 1024)
                if html_resp.ok:
                    cleaned_html = strip_non_content_html(html_resp.text(120_000))
                    # Only treat links in arXiv HTML as candidates (verified strictly in Stage 5),
                    # never blindly explicit unless found inside abstract/authors/explicit code sentence
                    code_ctx_re = re.compile(
                        r"(?:our\s+code|code\s+(?:is\s+)?available|official\s+(?:code|repo|implementation)|"
                        r"project\s+page|source\s+code|released\s+at|implementation\s+(?:is\s+)?available)",
                        re.IGNORECASE,
                    )
                    for u in extract_urls(cleaned_html):
                        gh = normalize_github_repo(u)
                        if gh:
                            idx = cleaned_html.find(u)
                            ctx = cleaned_html[max(0, idx - 240): idx + len(u) + 120] if idx >= 0 else ""
                            is_code_ctx = bool(code_ctx_re.search(ctx))
                            add_candidate(gh[0], gh[1], "arXiv HTML 全文", html_url, explicit=is_code_ctx)
                        elif is_candidate_project_page(u):
                            idx = cleaned_html.find(u)
                            ctx = cleaned_html[max(0, idx - 200): idx + len(u) + 100] if idx >= 0 else ""
                            if code_ctx_re.search(ctx) and not any(existing == u for existing, _ in project_pages):
                                project_pages.append((u, "arXiv HTML 全文"))

        # 2d. Europe PMC datalinks / OpenAlex OA PDF & arXiv cross-link
        if paper.epmc_source and paper.epmc_id and budget_left() > 8:
            dl_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{paper.epmc_source}/{paper.epmc_id}/datalinks?format=json"
            dl_resp = self.http.get(dl_url, timeout=min(10.0, budget_left()), max_bytes=128 * 1024)
            if dl_resp.ok:
                scan_text_for_links(dl_resp.text(), "Europe PMC DataLinks", paper.link, explicit=True, allow_project_pages=False)

        if paper.doi and (not open_pdf or not arxiv_id) and budget_left() > 8:
            oa_url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(paper.doi, safe='/')}"
            oa_resp = self.http.get(oa_url, timeout=min(10.0, budget_left()), max_bytes=128 * 1024)
            if oa_resp.ok:
                try:
                    oa = oa_resp.json()
                    best_oa = oa.get("best_oa_location") or {}
                    if not open_pdf and best_oa.get("pdf_url"):
                        open_pdf = best_oa["pdf_url"]
                    # Check if OpenAlex links to an arXiv preprint
                    for loc in oa.get("locations") or []:
                        lp = loc.get("landing_page_url") or ""
                        m_ax = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", lp)
                        if m_ax and not arxiv_id:
                            arxiv_id = m_ax.group(1)
                            paper.arxiv_id = arxiv_id
                            if not open_pdf:
                                open_pdf = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                            break
                except Exception:
                    pass

        # ------------------------------------------------------------------
        # Stage 3: Author project pages linked from the paper
        # ------------------------------------------------------------------
        verified_project_page = ""
        for proj_url, origin_label in project_pages[:2]:
            if budget_left() <= 6:
                break
            resp = self.http.get(proj_url, timeout=min(10.0, budget_left()), max_bytes=256 * 1024)
            if not resp.ok:
                continue
            raw_html = resp.text()
            visible = strip_html(raw_html)
            method_name = extract_method_name(paper.title)
            title_score = title_overlap_ratio(paper.title, visible)
            method_hit = bool(method_name and method_name.lower() in visible.lower())
            if title_score >= 0.55 or (method_hit and DOMAIN_TERMS_RE.search(visible)):
                verified_project_page = resp.final_url or proj_url
                # Strip head/script/style/footer template boilerplate (e.g., Nerfies/Twemoji) before scanning URLs
                content_html = strip_non_content_html(raw_html)
                for u in extract_urls(content_html):
                    gh = normalize_github_repo(u)
                    if gh:
                        add_candidate(
                            gh[0],
                            gh[1],
                            f"作者项目主页（来自{origin_label}）",
                            verified_project_page,
                            explicit=True,
                            from_project=True,
                        )
                    elif "huggingface.co" in u or "zenodo.org" in u or "osf.io" in u:
                        if u not in extra_resource_urls:
                            extra_resource_urls.append(u)

        # ------------------------------------------------------------------
        # Stage 4: Targeted GitHub Search API (if no explicit author repo yet)
        # ------------------------------------------------------------------
        has_explicit = any(c.explicit_in_paper for c in candidates.values())
        if not has_explicit and budget_left() > 6:
            queries = self._build_github_queries(paper)
            for q in queries:
                if budget_left() <= 5:
                    service_errors.append("budget_exceeded")
                    break
                github_search_attempted = True
                search_url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
                    {"q": q, "per_page": 5, "sort": "best-match"}
                )
                resp = self.http.get(search_url, timeout=min(10.0, budget_left()), github_api=True)
                if resp.ok:
                    github_search_succeeded = True
                    try:
                        items = resp.json().get("items") or []
                    except Exception:
                        items = []
                    for item in items:
                        full = item.get("full_name") or ""
                        if "/" in full:
                            owner, repo = full.split("/", 1)
                            add_candidate(owner, repo, "GitHub 检索", item.get("html_url") or canonical_github_url(owner, repo))
                    # Stop querying further if we already collected strong candidates from identifier/method search
                    if len(candidates) >= 5:
                        break
                else:
                    if resp.rate_limited:
                        service_errors.append("github_rate_limited")
                        break
                    elif resp.timed_out:
                        service_errors.append("github_timeout")
                    else:
                        service_errors.append(resp.error or f"github_http_{resp.status}")

        # ------------------------------------------------------------------
        # Stage 5: Verify top candidates via GitHub Repo + README + Contents
        # ------------------------------------------------------------------
        ordered_candidates = sorted(
            candidates.values(),
            key=lambda c: (not c.explicit_in_paper, not c.from_project_page),
        )[:5]

        evaluated: list[_EvaluatedRepo] = []
        for cand in ordered_candidates:
            if budget_left() <= 3:
                service_errors.append("budget_exceeded")
                break
            ev, err = self._evaluate_github_candidate(paper, cand, timeout=min(10.0, budget_left()))
            if err:
                service_errors.append(err)
            if ev is not None:
                evaluated.append(ev)

        # ------------------------------------------------------------------
        # Stage 6: Select the single most credible match & build output
        # ------------------------------------------------------------------
        best = self._pick_best_evaluation(evaluated)
        if best is not None:
            weights_info = extract_weights_info(best.readme, extra_resource_urls, best.releases)
            dataset_info, dataset_names = extract_dataset_info(paper, best.readme, extra_resource_urls)
            hardware_info = extract_hardware_info(best.readme)
            proj_page = verified_project_page
            if not proj_page and best.homepage and is_candidate_project_page(best.homepage):
                proj_page = best.homepage
            repro_hint = build_repro_hint(
                paper,
                best.status,
                best.is_placeholder,
                best.readme,
                best.root_entries,
                dataset_names,
                weights_info,
                hardware_info,
            )
            return ResourceMatch(
                status=best.status,
                repo_url=best.candidate.url,
                last_updated=best.last_updated,
                license_name=best.license_name,
                is_placeholder=best.is_placeholder,
                evidence_summary=best.evidence_summary,
                evidence_urls=best.evidence_urls,
                weights_info=weights_info,
                dataset_info=dataset_info,
                project_page=proj_page,
                open_pdf=open_pdf,
                hardware_info=hardware_info,
                repro_hint=repro_hint,
                doubt_note=best.doubt_note,
                checked_at=checked_at,
            )

        # No verified or candidate match survived
        dataset_info, dataset_names = extract_dataset_info(paper, "", extra_resource_urls)
        weights_info = extract_weights_info("", extra_resource_urls, [])

        # If a blocking service error prevented GitHub search or repo inspection -> unavailable
        if service_errors and (not github_search_succeeded or any("rate_limited" in e or "timeout" in e for e in service_errors)):
            err_desc = "GitHub API 限流" if any("rate_limited" in e for e in service_errors) else "外部请求超时或服务异常"
            return ResourceMatch(
                status=STATUS_UNAVAILABLE,
                evidence_summary=f"核验受阻（{err_desc}），未完成全部检索；请直接点击原文链接人工核对。",
                evidence_urls=[paper.link],
                weights_info=weights_info,
                dataset_info=dataset_info,
                project_page=verified_project_page,
                open_pdf=open_pdf,
                hardware_info="未知",
                repro_hint=build_repro_hint(paper, STATUS_UNAVAILABLE, False, "", [], dataset_names, weights_info, "未知"),
                checked_at=checked_at,
            )

        scope_note = "已核查论文元数据"
        if arxiv_id:
            scope_note += "、arXiv 页面与 HF Papers"
        if github_search_attempted:
            scope_note += " 及 GitHub 定向检索"
        scope_note += "，未发现可信公开仓库（不排除尚未开源或托管于非 GitHub 平台）。"

        return ResourceMatch(
            status=STATUS_NOT_FOUND,
            evidence_summary=scope_note,
            evidence_urls=[paper.link] + ([verified_project_page] if verified_project_page else []),
            weights_info=weights_info,
            dataset_info=dataset_info,
            project_page=verified_project_page,
            open_pdf=open_pdf,
            hardware_info="未知",
            repro_hint=build_repro_hint(paper, STATUS_NOT_FOUND, False, "", [], dataset_names, weights_info, "未知"),
            checked_at=checked_at,
        )

    def _build_github_queries(self, paper: PaperMeta) -> list[str]:
        queries: list[str] = []
        if paper.arxiv_id:
            queries.append(f'"{paper.arxiv_id}" in:readme,description')
        if paper.doi and not paper.arxiv_id:
            queries.append(f'"{paper.doi}" in:readme,description')
        method = extract_method_name(paper.title)
        if method:
            queries.append(f'"{method}" (fmri OR visual OR decoding OR reconstruction OR brain)')
            queries.append(f'"{method}" in:name,description')
        tokens = significant_title_tokens(paper.title)
        if len(tokens) >= 4:
            phrase = " ".join(tokens[:6])
            queries.append(f'"{phrase}"')
        # Deduplicate while keeping order, max 3 queries to stay rate-limit friendly
        deduped: list[str] = []
        for q in queries:
            if q not in deduped:
                deduped.append(q)
        return deduped[:3]

    def _evaluate_github_candidate(
        self,
        paper: PaperMeta,
        cand: _CandidateRepo,
        *,
        timeout: float,
    ) -> tuple[_EvaluatedRepo | None, str]:
        repo_api = f"https://api.github.com/repos/{cand.owner}/{cand.repo}"
        repo_resp = self.http.get(repo_api, timeout=timeout, github_api=True)

        if not repo_resp.ok:
            if repo_resp.rate_limited:
                return None, "github_rate_limited"
            if repo_resp.timed_out:
                return None, "github_timeout"
            if repo_resp.status == 404:
                if cand.explicit_in_paper:
                    src_label, src_url = cand.sources[0]
                    return (
                        _EvaluatedRepo(
                            candidate=cand,
                            status=STATUS_NEEDS_VERIFICATION,
                            score=30,
                            evidence_summary=f"{src_label}给出了该仓库链接，但 GitHub 返回 404（可能为私有、已改名或尚未公开）。",
                            evidence_urls=[src_url, cand.url],
                            doubt_note="论文链接指向的仓库当前无法公开访问",
                        ),
                        "",
                    )
                return None, ""
            return None, repo_resp.error or f"github_http_{repo_resp.status}"

        try:
            meta = repo_resp.json()
        except Exception:
            return None, "github_bad_json"

        repo_name = meta.get("name") or cand.repo
        full_name = meta.get("full_name") or f"{cand.owner}/{cand.repo}"
        description = meta.get("description") or ""
        pushed_at = (meta.get("pushed_at") or meta.get("updated_at") or "")[:10]
        lic_obj = meta.get("license") or {}
        spdx = lic_obj.get("spdx_id") or ""
        license_name = "" if spdx in ("", "NOASSERTION") else spdx
        homepage = (meta.get("homepage") or "").strip()
        repo_size = int(meta.get("size") or 0)

        # Reject awesome-lists / surveys unless paper explicitly pointed to it
        if not cand.explicit_in_paper and AWESOME_LIST_RE.search(repo_name):
            return None, ""

        # Fetch README
        readme_text = ""
        readme_resp = self.http.get(f"{repo_api}/readme", timeout=timeout, github_api=True)
        if readme_resp.ok:
            try:
                rm_json = readme_resp.json()
                raw_content = rm_json.get("content") or ""
                if rm_json.get("encoding") == "base64" and raw_content:
                    readme_text = base64.b64decode(raw_content).decode("utf-8", errors="replace")[:60_000]
            except Exception:
                pass
        elif readme_resp.rate_limited:
            return None, "github_rate_limited"

        # Fetch root directory entries to detect placeholder repos
        root_entries: list[str] = []
        has_code_files = False
        contents_resp = self.http.get(f"{repo_api}/contents", timeout=timeout, github_api=True)
        if contents_resp.ok:
            try:
                entries = contents_resp.json()
                if isinstance(entries, list):
                    for item in entries:
                        name = str(item.get("name") or "")
                        entry_type = str(item.get("type") or "")
                        root_entries.append(name)
                        low = name.lower()
                        if entry_type == "file" and Path(low).suffix in CODE_FILE_EXTENSIONS:
                            has_code_files = True
                        elif entry_type == "dir" and (
                            low in CODE_DIR_NAMES
                            or not low.startswith(".")
                            and low not in ("assets", "asset", "images", "image", "figs", "fig", "figures", "docs", "doc", "media", "static", "img")
                        ):
                            has_code_files = True
            except Exception:
                pass
        elif contents_resp.rate_limited:
            return None, "github_rate_limited"

        # Split README into main content vs References/Acknowledgements to prevent citation false positives
        readme_main, readme_refs = split_readme_main_and_refs(readme_text)
        main_and_desc = f"{full_name}\n{description}\n{readme_main}"

        # ALWAYS reject if README clearly belongs to a different paper/library (e.g., cited open_clip, twemoji)
        if check_repo_belongs_to_different_paper(paper, readme_main, description):
            return None, ""

        # Compute factual match signals
        arxiv_in_main = bool(paper.arxiv_id and paper.arxiv_id.lower() in main_and_desc.lower())
        doi_in_main = bool(paper.doi and paper.doi.lower() in main_and_desc.lower())
        title_ratio_header = title_overlap_ratio(paper.title, f"{description}\n{readme_main[:2200]}")
        title_ratio_main = title_overlap_ratio(paper.title, readme_main)
        strong_title_match = title_ratio_header >= 0.80 or title_ratio_main >= 0.90

        method = extract_method_name(paper.title) or extract_abstract_acronym(paper.raw_abstract)
        method_in_name = bool(method and normalize_text(method) in normalize_text(repo_name))
        method_in_main = bool(method and re.search(rf"\b{re.escape(method)}\b", main_and_desc, re.IGNORECASE))
        domain_hit = bool(DOMAIN_TERMS_RE.search(main_and_desc))

        # Author identity verification
        surnames = extract_author_surnames(paper.authors)
        owner_norm = re.sub(r"[^a-z]", "", cand.owner.lower())
        author_owner_match = any(len(s) >= 3 and s in owner_norm for s in surnames)

        # Check author overlap in README header / BibTeX
        bibtex_blocks = extract_bibtex_blocks(readme_main)
        author_bib_hits = 0
        if surnames and bibtex_blocks:
            bib_text = " ".join(bibtex_blocks).lower()
            author_bib_hits = sum(1 for s in surnames if re.search(rf"\b{re.escape(s)}\b", bib_text))
        author_header_hits = 0
        if surnames:
            header_low = readme_main[:2500].lower()
            author_header_hits = sum(1 for s in surnames if re.search(rf"\b{re.escape(s)}\b", header_low))

        # Optionally fetch owner profile name if we have strong paper match but no owner login match yet
        if (
            (arxiv_in_main or doi_in_main or strong_title_match)
            and not author_owner_match
            and not cand.explicit_in_paper
            and surnames
        ):
            user_resp = self.http.get(f"https://api.github.com/users/{cand.owner}", timeout=min(6.0, timeout), github_api=True)
            if user_resp.ok:
                try:
                    profile_name = (user_resp.json().get("name") or "").lower()
                    if any(len(s) >= 3 and re.search(rf"\b{re.escape(s)}\b", profile_name) for s in surnames):
                        author_owner_match = True
                except Exception:
                    pass

        official_claim = bool(OFFICIAL_CLAIM_RE.search(f"{description}\n{readme_main[:3000]}"))
        third_party_claim = bool(THIRD_PARTY_CLAIM_RE.search(f"{description}\n{readme_main[:3000]}"))
        # Placeholder detection: no code files in root (or tiny repo) AND coming-soon wording or README-only repo
        readme_placeholder_phrase = bool(PLACEHOLDER_PHRASE_RE.search(readme_main[:4000]))
        is_placeholder = (not has_code_files) and (
            readme_placeholder_phrase or repo_size <= 200 or (len(root_entries) <= 4 and bool(root_entries))
        )

        # Require actual paper identity correspondence — keywords/dataset/stars alone NEVER qualify
        paper_identity_confirmed = cand.explicit_in_paper or arxiv_in_main or doi_in_main or strong_title_match

        # Check if repo ONLY mentions paper in References/Acknowledgements -> reject false positive
        if not paper_identity_confirmed:
            if paper.arxiv_id and paper.arxiv_id.lower() in readme_refs.lower():
                return None, ""
            if title_overlap_ratio(paper.title, readme_refs) >= 0.75:
                return None, ""

        # Classification decision tree
        status = ""
        score = 0
        evidence_bits: list[str] = []
        evidence_urls: list[str] = []
        doubt_note = ""

        for lbl, url in cand.sources:
            if url not in evidence_urls:
                evidence_urls.append(url)
        if cand.url not in evidence_urls:
            evidence_urls.append(cand.url)

        if cand.explicit_in_paper:
            src_lbl, _ = cand.sources[0]
            # Even for links extracted from paper/project pages, require positive consistency with THIS paper
            # so third-party libraries/templates (e.g. open_clip, twemoji, nerfies) are NEVER marked as 作者实现
            direct_metadata_src = src_lbl in ("论文摘要", "arXiv 备注", "arXiv 原文页")
            explicit_corroborated = (
                arxiv_in_main
                or doi_in_main
                or title_ratio_header >= 0.55
                or title_ratio_main >= 0.65
                or (method_in_name and (domain_hit or is_placeholder))
                or (method_in_main and domain_hit)
                or (author_owner_match and (domain_hit or is_placeholder or direct_metadata_src))
                or (author_header_hits >= 1 and domain_hit)
                or (is_placeholder and (direct_metadata_src or domain_hit))
            )
            if not explicit_corroborated:
                return None, ""

            evidence_bits.append(f"{src_lbl}明确给出该仓库链接")
            if arxiv_in_main:
                evidence_bits.append(f"README 包含 arXiv:{paper.arxiv_id}")
            elif doi_in_main:
                evidence_bits.append("README 包含目标 DOI")
            elif strong_title_match or title_ratio_header >= 0.55:
                evidence_bits.append("README 标题与目标论文一致")
            elif method_in_name and domain_hit:
                evidence_bits.append(f"仓库名匹配方法 {method} 且内容属于脑视觉解码领域")
            elif author_owner_match:
                evidence_bits.append("仓库维护者与论文作者姓名匹配")
            status = STATUS_AUTHOR_PLACEHOLDER if is_placeholder else STATUS_AUTHOR
            score = 100 - (5 if is_placeholder else 0)
        elif paper_identity_confirmed:
            if arxiv_in_main:
                evidence_bits.append(f"README/简介包含目标论文 arXiv:{paper.arxiv_id}")
            if doi_in_main:
                evidence_bits.append(f"README/简介包含目标论文 DOI:{paper.doi}")
            if strong_title_match:
                evidence_bits.append("README 标题与目标论文高度一致")

            strong_author_link = author_owner_match or author_bib_hits >= 2 or (len(surnames) == 1 and author_bib_hits == 1)
            if third_party_claim:
                evidence_bits.append("README 明确标注为非官方/第三方复现")
                status = STATUS_THIRD_PARTY
                score = 80
            elif official_claim and (strong_author_link or author_header_hits >= 1 or not surnames):
                evidence_bits.append("README 声明为官方实现且作者/引用信息一致")
                status = STATUS_AUTHOR_PLACEHOLDER if is_placeholder else STATUS_AUTHOR
                score = 92 - (5 if is_placeholder else 0)
            elif author_owner_match:
                evidence_bits.append("仓库维护者与论文作者姓名匹配")
                status = STATUS_AUTHOR_PLACEHOLDER if is_placeholder else STATUS_AUTHOR
                score = 88 - (5 if is_placeholder else 0)
            elif re.search(r"\b(?:pytorch|tensorflow|jax)?\s*implementation\s+of\b", f"{description}\n{readme_main[:2000]}", re.IGNORECASE) and not official_claim and not author_owner_match:
                evidence_bits.append("README 声明为该论文的实现但未见官方标识且维护者与作者不重合")
                status = STATUS_THIRD_PARTY
                score = 72
            else:
                doubt_note = "README 对应目标论文，但未见明确官方声明或作者身份交叉印证，归属待人工确认"
                evidence_bits.append(doubt_note)
                status = STATUS_NEEDS_VERIFICATION
                score = 55
        elif method_in_name and method_in_main and domain_hit and not AWESOME_LIST_RE.search(repo_name):
            # Same distinctive method name + same domain, but missing paper title/arXiv/DOI -> needs verification ONLY if authors or README don't contradict
            if author_owner_match or author_header_hits >= 2:
                doubt_note = f"仓库名与方法名 {method} 一致且涉及 fMRI/视觉解码，但 README 未附目标论文链接或完整标题，需人工确认"
                evidence_bits.append(doubt_note)
                status = STATUS_NEEDS_VERIFICATION
                score = 45
            else:
                # Could easily be a same-name unrelated repo -> reject unless method name is very specific and README explicitly mentions same task
                if len(method) >= 8 and "-" in method and domain_hit:
                    doubt_note = f"仓库名与方法名 {method} 相同且涉及同类主题，但缺少论文链接、标题与作者核验依据"
                    evidence_bits.append(doubt_note)
                    status = STATUS_NEEDS_VERIFICATION
                    score = 40
                else:
                    return None, ""
        else:
            return None, ""

        # Fetch releases only for confirmed author/third-party non-placeholder repos
        releases: list[dict[str, Any]] = []
        if status in (STATUS_AUTHOR, STATUS_THIRD_PARTY) and not is_placeholder:
            rel_resp = self.http.get(f"{repo_api}/releases?per_page=3", timeout=min(6.0, timeout), github_api=True)
            if rel_resp.ok:
                try:
                    data = rel_resp.json()
                    if isinstance(data, list):
                        releases = data
                except Exception:
                    pass

        if is_placeholder and status == STATUS_AUTHOR_PLACEHOLDER:
            evidence_bits.append("根目录未见代码文件，判定为占位仓库（代码待发布）")

        return (
            _EvaluatedRepo(
                candidate=cand,
                status=status,
                score=score,
                last_updated=pushed_at,
                license_name=license_name,
                is_placeholder=is_placeholder,
                readme=readme_text,
                root_entries=root_entries,
                releases=releases,
                homepage=homepage,
                evidence_summary="；".join(evidence_bits) + "。",
                evidence_urls=evidence_urls,
                doubt_note=doubt_note,
            ),
            "",
        )

    @staticmethod
    def _pick_best_evaluation(evaluated: list[_EvaluatedRepo]) -> _EvaluatedRepo | None:
        if not evaluated:
            return None
        priority = {
            STATUS_AUTHOR: 5,
            STATUS_AUTHOR_PLACEHOLDER: 4,
            STATUS_THIRD_PARTY: 3,
            STATUS_NEEDS_VERIFICATION: 2,
        }
        evaluated.sort(
            key=lambda e: (priority.get(e.status, 0), e.score, e.last_updated),
            reverse=True,
        )
        return evaluated[0]


# ---------------------------------------------------------------------------
# Separate Resource Cache (paper_resources_cache.json)
# ---------------------------------------------------------------------------

class ResourceCache:
    """Persistent JSON cache for code/resource matching, separate from papers.json."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self._data = {}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = raw
        except Exception:
            self._data = {}

    def get(self, key: str, now: datetime.datetime | None = None) -> ResourceMatch | None:
        entry = self._data.get(key)
        if not isinstance(entry, dict):
            return None
        status = entry.get("status", "")
        ttl_days = CACHE_TTL_DAYS.get(status, 0)
        if ttl_days <= 0:
            return None
        checked_at = entry.get("checked_at") or ""
        try:
            ts = datetime.datetime.fromisoformat(checked_at.replace("Z", "+00:00"))
        except Exception:
            return None
        ref_now = now or datetime.datetime.now(datetime.timezone.utc)
        if (ref_now - ts) > datetime.timedelta(days=ttl_days):
            return None
        return ResourceMatch.from_dict(entry)

    def put(self, key: str, match: ResourceMatch) -> None:
        # Store everything except secrets (ResourceMatch contains only public fields)
        if match.status == STATUS_UNAVAILABLE:
            # Do not overwrite a valid cached record with a transient failure,
            # and do not cache transient errors as fresh hits.
            if key not in self._data:
                self._data[key] = match.to_dict()
            return
        self._data[key] = match.to_dict()

    def save(self) -> None:
        self.path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )


# ---------------------------------------------------------------------------
# Email formatting helper for a single paper's 复现资源 block
# ---------------------------------------------------------------------------

def format_resource_block(match: ResourceMatch) -> str:
    """Format the 复现资源 section according to HANDOFF.md specification."""
    lines = [
        "复现资源",
        f"代码归属　{match.status_label}",
    ]

    if match.repo_url:
        repo_line = f"仓库链接　{match.repo_url}"
        meta_parts: list[str] = []
        if match.last_updated:
            meta_parts.append(f"最近更新 {match.last_updated}")
        if match.license_name:
            meta_parts.append(f"许可证 {match.license_name}")
        if meta_parts:
            repo_line += "　" + " · ".join(meta_parts)
        lines.append(repo_line)
    else:
        lines.append("仓库链接　无")

    # Evidence line with clickable URLs
    ev_text = match.evidence_summary or "无"
    if match.evidence_urls:
        ev_urls = " | ".join(match.evidence_urls[:3])
        lines.append(f"匹配证据　{ev_text}（{ev_urls}）")
    else:
        lines.append(f"匹配证据　{ev_text}")

    # Weights, datasets, open PDF, project page, GPU/VRAM
    wd_parts = [match.weights_info, match.dataset_info]
    if match.project_page:
        wd_parts.append(f"项目主页：{match.project_page}")
    if match.open_pdf:
        wd_parts.append(f"开放 PDF：{match.open_pdf}")
    wd_parts.append(f"显存需求：{match.hardware_info}")
    lines.append("权重与数据　" + "；".join(wd_parts))

    lines.append(f"复现提示　{match.repro_hint or '公开实验配置信息有限，建议先核对原文方法与数据划分。'}")
    return "\n".join(lines)
