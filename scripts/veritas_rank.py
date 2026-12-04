#!/usr/bin/env python3
"""
VeritasRank: Contamination-Resilient Global LLM Ranking Pipeline
----------------------------------------------------------------
Fetches unauthenticated public LLM catalogs and benchmark datasets, applies
3-tier provenance gating, temporal contamination decay, 2-stage hierarchical
2PL Bayesian IRT (MAP + Laplace uncertainty), anti-benchmaxxing residual auditing,
and exports language-agnostic, cleanly formatted CSV + JSON metadata artifacts.

Zero API keys required. No local LLM inference executed.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import logging
import math
import os
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
import yaml
from scipy.optimize import minimize
from scipy.special import expit

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("veritas_rank")

UTC = dt.timezone.utc

# ---------------------------------------------------------------------------
# Public Zero-Auth Endpoints
# ---------------------------------------------------------------------------
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models?output_modalities=all"
MODELS_DEV_URL = "https://models.dev/api.json?type=all"
EPOCH_MODELS_CSV_URL = "https://epoch.ai/data/all_ai_models.csv"
EPOCH_BENCH_ZIP_URL = "https://epoch.ai/data/benchmark_data.zip"
LMARENA_TEXT_SC_PARQUET_URL = (
    "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset/"
    "resolve/main/text_style_control/latest-00000-of-00001.parquet"
)
LMARENA_VISION_SC_PARQUET_URL = (
    "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset/"
    "resolve/main/vision_style_control/latest-00000-of-00001.parquet"
)
LMARENA_WEBDEV_PARQUET_URL = (
    "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset/"
    "resolve/main/webdev/latest-00000-of-00001.parquet"
)
LMARENA_AGENT_PARQUET_URL = (
    "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset/"
    "resolve/main/agent/latest-00000-of-00001.parquet"
)
LIVEBENCH_HOME_URL = "https://livebench.ai/"
AIDER_POLYGLOT_YML_URL = (
    "https://raw.githubusercontent.com/Aider-AI/aider/main/"
    "aider/website/_data/polyglot_leaderboard.yml"
)
SWEBENCH_JSON_URL = (
    "https://raw.githubusercontent.com/SWE-bench/swe-bench.github.io/"
    "master/data/leaderboards.json"
)
HF_OFFICIAL_DATASETS_URL = (
    "https://huggingface.co/api/datasets?filter=benchmark:official&limit=50"
)

# ---------------------------------------------------------------------------
# Ranking Parameters
# ---------------------------------------------------------------------------
AXIS_WEIGHTS = {
    "reasoning": 0.30,
    "coding": 0.30,
    "agentic": 0.20,
    "alignment": 0.20,
}

TEMPORAL_DECAY_KAPPA = 0.035      # Static exposure decay per month
LCB_LAMBDA = 0.50                 # Balanced uncertainty discount paired with hierarchical prior
CAPABILITY_MODIFIER_BETA = 0.22   # Bounded z-score shift for tools/context/multimodal readiness
BENCHMAXX_PENALTY_GAMMA = 0.55

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "VeritasRank/1.5 (Open Research Pipeline)"})


# ---------------------------------------------------------------------------
# Region, Organization & Provider Governance
# ---------------------------------------------------------------------------
GATEWAY_PROVIDERS = {
    "302ai", "abacus", "adzuki", "aihubmix", "aimlapi", "anonrouter", "anyapi",
    "auriko", "clarifai", "cloudflare-ai-gateway", "commandcode", "concentrate",
    "doubleword", "edenai", "empiriolabs", "frogbot", "helicone", "impossibl",
    "inference", "jiekou", "kenari", "kilo", "llmgateway", "llmgateway-providers",
    "meganova", "merge-gateway", "model-oracle-ai", "modelscope", "nano-gpt",
    "ofox", "openrouter", "orcarouter", "pioneer", "poe", "qihang-ai", "qvac",
    "requesty", "submodel", "vercel", "zenmux",
}

FIRST_PARTY_OR_CLOUD_PRIORITY = [
    "openrouter",
    "openai", "anthropic", "google", "google-vertex", "amazon-bedrock", "azure",
    "deepseek", "mistral", "xai", "alibaba", "alibaba-cn", "dashscope", "zhipu",
    "moonshot", "cohere", "volcengine", "inception", "arcee", "poolside",
    "together", "fireworks", "deepinfra", "baseten", "groq", "cerebras",
    "digitalocean", "siliconflow", "novita-ai", "crusoe",
    "cloudflare-workers-ai", "ollama-cloud", "huggingface",
]

COUNTRY_TO_ISO = {
    "united states of america": "US", "united states": "US", "usa": "US",
    "china": "CN", "hong kong": "HK", "france": "FR",
    "united kingdom": "GB", "uk": "GB", "canada": "CA",
    "south korea": "KR", "korea": "KR", "united arab emirates": "AE",
    "israel": "IL", "switzerland": "CH", "germany": "DE",
    "japan": "JP", "singapore": "SG", "india": "IN",
    "netherlands": "NL", "sweden": "SE", "russia": "RU",
    "taiwan": "TW", "spain": "ES", "italy": "IT",
    "poland": "PL", "australia": "AU",
}

ORG_NORMALIZE = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "google research": "Google",
    "meta": "Meta",
    "meta ai": "Meta",
    "meta-models": "Meta",
    "facebook": "Meta",
    "xai": "xAI",
    "x-ai": "xAI",
    "spacexsi": "xAI",
    "deepseek": "DeepSeek",
    "alibaba": "Alibaba",
    "qwen": "Alibaba",
    "z.ai": "Z.ai",
    "zai-org": "Z.ai",
    "zhipu": "Z.ai",
    "moonshot": "Moonshot",
    "moonshotai": "Moonshot",
    "mistral": "Mistral",
    "mistralai": "Mistral",
    "minimax": "MiniMax",
    "xiaomi": "Xiaomi",
    "xiaomimimo": "Xiaomi",
    "stepfun": "StepFun",
    "stepfun-ai": "StepFun",
    "bytedance": "ByteDance",
    "bytedance-seed": "ByteDance",
    "tencent": "Tencent",
    "baidu": "Baidu",
    "nvidia": "NVIDIA",
    "microsoft": "Microsoft",
    "amazon": "Amazon",
    "cohere": "Cohere",
    "coherelabs": "Cohere",
    "allenai": "AllenAI",
    "ibm": "IBM",
    "ibm-granite": "IBM",
    "thinkingmachines": "Thinking Machines",
    "thinking machines": "Thinking Machines",
    "ant group": "Ant Group",
    "inclusionai": "Ant Group",
    "meituan": "Meituan",
    "meituan inc": "Meituan",
    "meituan-longcat": "Meituan",
    "upstage": "Upstage",
    "ai21 labs": "AI21",
    "ai21": "AI21",
    "inception": "Inception",
    "reka": "Reka",
    "reka ai": "Reka",
    "rekaai": "Reka",
    "perplexity": "Perplexity",
    "perplexity-ai": "Perplexity",
    "01.ai": "01.AI",
    "cognition": "Cognition",
    "cursor": "Cursor",
    "databricks": "Databricks",
    "mosaicml": "Databricks",
    "liquidai": "LiquidAI",
    "reflection": "Reflection",
    "prime intellect": "Prime Intellect",
    "nexusflow": "Nexusflow",
    "arcee": "Arcee",
    "arcee ai": "Arcee",
    "tii": "TII",
    "technology innovation institute": "TII",
    "internlm": "Shanghai AI Lab",
    "shanghai ai lab": "Shanghai AI Lab",
    "openbmb": "OpenBMB",
    "openbmb (open lab for big model base)": "OpenBMB",
    "aleph-alpha": "Aleph Alpha",
    "lgai-exaone": "LG AI",
    "motif-technologies": "Motif",
    "radixark": "RadixArk",
    "poolside": "Poolside",
    "fireworks": "Fireworks",
    "together": "Together",
    "together ai": "Together",
}

ORG_DEFAULT_REGION = {
    "OpenAI": "US", "Anthropic": "US", "Google": "US", "Meta": "US", "xAI": "US",
    "NVIDIA": "US", "Microsoft": "US", "Amazon": "US", "IBM": "US", "AllenAI": "US",
    "Thinking Machines": "US", "Inception": "US", "Reka": "US", "Perplexity": "US",
    "Cognition": "US", "Cursor": "US", "Databricks": "US", "LiquidAI": "US",
    "Reflection": "US", "Prime Intellect": "US", "Nexusflow": "US", "Arcee": "US",
    "Together": "US", "Fireworks": "US", "RadixArk": "US", "Poolside": "US",
    "DeepSeek": "CN", "Alibaba": "CN", "Z.ai": "CN", "Moonshot": "CN",
    "MiniMax": "CN", "Xiaomi": "CN", "StepFun": "CN", "ByteDance": "CN",
    "Tencent": "CN", "Baidu": "CN", "Ant Group": "CN", "Meituan": "CN",
    "01.AI": "CN", "Shanghai AI Lab": "CN", "OpenBMB": "CN",
    "Mistral": "FR", "Cohere": "CA", "Upstage": "KR", "LG AI": "KR",
    "Motif": "KR", "AI21": "IL", "TII": "AE", "Aleph Alpha": "DE",
}


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class Observation:
    raw_model_name: str
    canonical_id: str
    variant_tag: str
    benchmark_id: str
    axis: str
    score: float
    provenance_tier: int
    source_name: str
    bench_release_date: Optional[dt.datetime] = None
    obs_date: Optional[dt.datetime] = None
    stderr: Optional[float] = None
    is_static: bool = False


@dataclass
class ModelMetadata:
    canonical_id: str
    display_name: str
    organization: str = ""
    region: str = ""
    release_date: Optional[dt.datetime] = None
    open_weights: bool = False
    params_total: Optional[float] = None
    params_active: Optional[float] = None
    training_flops: Optional[float] = None
    context_length: Optional[int] = None
    max_output_tokens: Optional[int] = None
    input_price_per_m: Optional[float] = None
    output_price_per_m: Optional[float] = None
    tool_calling: bool = False
    structured_output: bool = False
    reasoning_mode: bool = False
    vision_in: bool = False
    audio_in: bool = False
    video_in: bool = False
    openrouter_id: Optional[str] = None
    hf_id: Optional[str] = None
    providers: Set[str] = field(default_factory=set)
    endpoints_active: bool = False
    catalog_sources: Set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------
# Helpers: Normalization & Canonical Entity Resolution
# ---------------------------------------------------------------------------
def parse_date(val: Any) -> Optional[dt.datetime]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if isinstance(val, (int, float)) and val > 1_000_000_000:
        try:
            return dt.datetime.fromtimestamp(float(val), tz=UTC)
        except Exception:
            return None
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null", "unknown", "nat"}:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m", "%Y%m%d"):
        try:
            return dt.datetime.strptime(s[: len(fmt) + 2], fmt).replace(tzinfo=UTC)
        except Exception:
            pass
    try:
        ts = pd.to_datetime(s, utc=True, errors="coerce")
        if pd.notna(ts):
            return ts.to_pydatetime()
    except Exception:
        pass
    return None


def safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return None


def infer_org_from_name(raw_name: str) -> str:
    if "/" in raw_name:
        ns = raw_name.split("/", 1)[0].strip().lower()
        if ns in ORG_NORMALIZE:
            return ORG_NORMALIZE[ns]
    low = raw_name.lower()
    inferred = [
        ("claude", "Anthropic"), ("gpt-", "OpenAI"), ("o1", "OpenAI"),
        ("o3", "OpenAI"), ("o4", "OpenAI"), ("codex", "OpenAI"),
        ("chatgpt", "OpenAI"), ("gemini", "Google"), ("gemma", "Google"),
        ("palm", "Google"), ("deepseek", "DeepSeek"), ("qwen", "Alibaba"),
        ("qwq", "Alibaba"), ("llama", "Meta"), ("muse-", "Meta"),
        ("muse ", "Meta"), ("grok", "xAI"), ("mistral", "Mistral"),
        ("mixtral", "Mistral"), ("ministral", "Mistral"), ("codestral", "Mistral"),
        ("devstral", "Mistral"), ("magistral", "Mistral"), ("pixtral", "Mistral"),
        ("glm", "Z.ai"), ("chatglm", "Z.ai"), ("kimi", "Moonshot"),
        ("minimax", "MiniMax"), ("mimo", "Xiaomi"), ("step-", "StepFun"),
        ("step ", "StepFun"), ("phi-", "Microsoft"), ("wizardlm", "Microsoft"),
        ("command", "Cohere"), ("c4ai-", "Cohere"), ("aya-", "Cohere"),
        ("nova", "Amazon"), ("ergo", "Amazon"), ("ernie", "Baidu"),
        ("seed", "ByteDance"), ("doubao", "ByteDance"), ("dola-seed", "ByteDance"),
        ("hunyuan", "Tencent"), ("hy3", "Tencent"), ("hy4", "Tencent"),
        ("olmo", "AllenAI"), ("molmo", "AllenAI"), ("nemotron", "NVIDIA"),
        ("granite", "IBM"), ("mercury", "Inception"), ("jamba", "AI21"),
        ("yi-", "01.AI"), ("longcat", "Meituan"), ("ling-", "Ant Group"),
        ("ring-", "Ant Group"), ("swe-1", "Cognition"), ("swe-2", "Cognition"),
        ("composer", "Cursor"), ("solar", "Upstage"), ("beam-", "Reflection"),
        ("reka", "Reka"),
    ]
    for pref, org in inferred:
        if pref in low:
            return org
    return ""


def normalize_org(raw_org: str, raw_name: str = "") -> str:
    s = str(raw_org or "").strip()
    if "," in s:
        s = s.split(",", 1)[0].strip()
    key = s.lower()

    name_org = infer_org_from_name(raw_name) if raw_name else ""
    if key in {"", "nan", "none", "unknown"} or key in GATEWAY_PROVIDERS:
        return name_org or ""
    if key in ORG_NORMALIZE:
        return ORG_NORMALIZE[key]
    return name_org or s


def normalize_region(raw_country: str, org: str = "") -> str:
    s = str(raw_country or "").strip()
    if s and s.lower() not in {"nan", "none", "unknown"}:
        codes = []
        for part in re.split(r"[,;/]+", s):
            p = part.strip().lower()
            if p in COUNTRY_TO_ISO:
                codes.append(COUNTRY_TO_ISO[p])
            elif len(part.strip()) == 2 and part.strip().isalpha():
                codes.append(part.strip().upper())
        if codes:
            return Counter(codes).most_common(1)[0][0]
    return ORG_DEFAULT_REGION.get(org, "")


def clean_display_name(raw_name: str) -> str:
    s = str(raw_name or "").strip()
    if ":" in s:
        prefix, rest = s.split(":", 1)
        if len(prefix.strip()) <= 24 and rest.strip():
            s = rest.strip()
    s = s.replace("--", " ")
    s = re.sub(r"_(?:high|medium|low|max|none|unknown|xhigh|minimal)$", "", s, flags=re.IGNORECASE)
    return s.strip()


def pick_primary_provider(providers: Set[str], openrouter_id: Optional[str], open_weights: bool) -> str:
    if openrouter_id:
        return "openrouter"
    for p in FIRST_PARTY_OR_CLOUD_PRIORITY:
        if p in providers:
            return p
    non_gw = sorted(p for p in providers if p not in GATEWAY_PROVIDERS)
    if non_gw:
        return non_gw[0]
    if providers:
        return sorted(providers)[0]
    return "open_weights" if open_weights else "proprietary"


_ROUTER_SUFFIX_RE = re.compile(r":(free|beta|extended|nitro|floor|exacto|batch)$", re.IGNORECASE)
_BEDROCK_VER_RE = re.compile(r"(?:-v\d+)?:\d+$")
_MONTH_YEAR_PARENS_RE = re.compile(
    r"\s*\((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+20\d{2}\)",
    re.IGNORECASE,
)
_ISO_DATE_PARENS_RE = re.compile(r"\s*\(20\d{2}(?:[-/]?\d{2}){1,2}\)")
_EFFORT_PARENS_RE = re.compile(
    r"\s*\(\s*(?:\d+k\s+)?(?:reasoning|thinking|non-thinking|no[-_\s]?think(?:ing)?|minimal|low|medium|high|xhigh|max|default)[^)]*\)\s*$",
    re.IGNORECASE,
)
_UNDERSCORE_VARIANT_RE = re.compile(
    r"_(?:none|unknown|default|minimal|low|medium|high|xhigh|max|pro(?:max|xhigh|unknown)|thinking|non-thinking|nothink|\d+k)$",
    re.IGNORECASE,
)
_HYPHEN_EFFORT_RE = re.compile(
    r"[-:](?:minimal|low|high|xhigh|none|unknown|non-thinking|nothink|no-think)$",
    re.IGNORECASE,
)
_ISO_DATE_TAG_RE = re.compile(r"[-_](?:20\d{2}[-_]\d{2}[-_]\d{2}|20\d{6})(?=$|[-_])")


def split_model_and_variant(raw_name: str, strip_iso_dates: bool = False) -> Tuple[str, str]:
    s = str(raw_name).strip()
    if not s:
        return "unknown", "default"

    variant = "default"
    s = _ROUTER_SUFFIX_RE.sub("", s)
    s = _BEDROCK_VER_RE.sub("", s)
    if "/" in s:
        s = s.rsplit("/", 1)[-1]

    s = _MONTH_YEAR_PARENS_RE.sub("", s).strip()

    for _ in range(2):
        m_p = _EFFORT_PARENS_RE.search(s)
        if m_p:
            txt = m_p.group(0).lower()
            for kw in ("non-thinking", "no-think", "nothink", "xhigh", "high", "medium", "low", "minimal", "max", "thinking"):
                if kw in txt:
                    variant = kw
                    break
            m_k = re.search(r"\b(\d+k)\b", txt)
            if m_k and variant == "default":
                variant = m_k.group(1)
            s = s[: m_p.start()].strip()
            continue

        m_u = _UNDERSCORE_VARIANT_RE.search(s)
        if m_u:
            variant = m_u.group(0)[1:].lower()
            s = s[: m_u.start()].strip()
            continue

        m_h = _HYPHEN_EFFORT_RE.search(s)
        if m_h:
            variant = m_h.group(0)[1:].lower()
            s = s[: m_h.start()].strip()
            continue

        if strip_iso_dates:
            s_new = _ISO_DATE_PARENS_RE.sub("", s).strip()
            s_new = _ISO_DATE_TAG_RE.sub("", s_new).strip()
            if s_new != s:
                s = s_new
                continue
        break

    s_clean = s.lower()
    if strip_iso_dates:
        s_clean = _ISO_DATE_PARENS_RE.sub("", s_clean)
        s_clean = _ISO_DATE_TAG_RE.sub("", s_clean)

    s_clean = re.sub(r"\bdola[-_\s]?seed\b", "doubao-seed", s_clean)
    s_clean = re.sub(r"\b(?:instruct|fp8|bf16|int4|int8)\b", "", s_clean)
    s_clean = re.sub(r"[^a-z0-9]+", "-", s_clean).strip("-")

    tokens = [t for t in s_clean.split("-") if t]
    tokens = [t for t in tokens if t not in {"preview", "latest", "chat", "api", "it"}]
    if len(tokens) >= 2 and tokens[-1] == "0" and tokens[-2].isdigit():
        tokens.pop()
    canonical = "-".join(tokens) if tokens else s.lower()

    m_cl = re.match(r"^(claude)-(\d+(?:-\d+)*)-(opus|sonnet|haiku|fable|mythos)(.*)$", canonical)
    if m_cl:
        canonical = f"{m_cl.group(1)}-{m_cl.group(3)}-{m_cl.group(2)}{m_cl.group(4)}"

    return canonical, variant


def resolve_canonical(raw_name: str, registry: Dict[str, ModelMetadata]) -> Tuple[str, str]:
    c_exact, variant = split_model_and_variant(raw_name, strip_iso_dates=False)
    c_nodate, _ = split_model_and_variant(raw_name, strip_iso_dates=True)

    candidates = [c_exact, c_nodate]
    # Unify explicit 1.0 suffixes (e.g. "Muse Wonder 1.0" -> "muse-wonder") without touching .1 models
    if re.search(r"[-_\s]1[.\-]0(?=$|[-_\s])", raw_name):
        candidates.append(re.sub(r"-1$", "", c_nodate))

    c_noprov = re.sub(r"-(?:together|fireworks|alibaba|nebius|novita|deepinfra)$", "", c_nodate)
    candidates.append(c_noprov)
    candidates.append(re.sub(r"-(?:1-)?0$", "", c_noprov))
    candidates.append(re.sub(r"-(?:17b-(?:16e|128e)|816b-a42b|501b-a23b)$", "", c_noprov))
    candidates.append(re.sub(r"-(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?:-reasoning)?$", "", c_noprov))

    for cand in candidates:
        if cand and cand in registry:
            return cand, variant

    if re.search(r"-(?:202[5-9]\d{4})$", c_exact):
        return c_nodate, variant
    return c_exact, variant


def ensure_registered(
    canon: str,
    raw_name: str,
    registry: Dict[str, ModelMetadata],
    catalog_tag: str,
) -> ModelMetadata:
    meta = registry.get(canon)
    if meta is None:
        org = normalize_org("", raw_name)
        meta = ModelMetadata(
            canonical_id=canon,
            display_name=clean_display_name(raw_name),
            organization=org,
            region=normalize_region("", org),
        )
        registry[canon] = meta
    meta.catalog_sources.add(catalog_tag)
    return meta


# ---------------------------------------------------------------------------
# Layer A Ingestion: Catalogs, Properties & Capabilities
# ---------------------------------------------------------------------------
def ingest_openrouter(registry: Dict[str, ModelMetadata]) -> None:
    log.info("Fetching OpenRouter catalog...")
    try:
        resp = SESSION.get(OPENROUTER_MODELS_URL, timeout=30)
        resp.raise_for_status()
        items = resp.json().get("data", [])
    except Exception as exc:
        log.warning("OpenRouter fetch failed: %s", exc)
        return

    count = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id", "")
        if not model_id or model_id.startswith("~"):
            continue
        if any(model_id.endswith(suf) for suf in (":free", ":batch", ":extended")):
            continue
        arch = item.get("architecture") or {}
        out_mods = arch.get("output_modalities") or []
        if "text" not in out_mods and out_mods:
            continue

        canon, _ = resolve_canonical(model_id, registry)
        name = item.get("name") or model_id
        pricing = item.get("pricing") or {}
        p_in = safe_float(pricing.get("prompt"))
        p_out = safe_float(pricing.get("completion"))
        p_in_m = p_in * 1_000_000 if (p_in is not None and p_in >= 0) else None
        p_out_m = p_out * 1_000_000 if (p_out is not None and p_out >= 0) else None

        params_supported = set(item.get("supported_parameters") or [])
        in_mods = {str(x).lower() for x in (arch.get("input_modalities") or ["text"])}
        top_prov = item.get("top_provider") or {}
        ctx = item.get("context_length") or top_prov.get("context_length")
        max_out = top_prov.get("max_completion_tokens")
        hf_id = item.get("hugging_face_id") or None
        created_dt = parse_date(item.get("created"))

        meta = ensure_registered(canon, name, registry, "openrouter")
        org = normalize_org("", model_id)
        if org and not meta.organization:
            meta.organization = org
            meta.region = normalize_region("", org)
        meta.display_name = clean_display_name(name)
        meta.openrouter_id = model_id
        meta.providers.add("openrouter")
        meta.endpoints_active = True
        if hf_id:
            meta.hf_id = hf_id
            meta.open_weights = True
        if ctx and (meta.context_length is None or ctx > meta.context_length):
            meta.context_length = int(ctx)
        if max_out:
            meta.max_output_tokens = int(max_out)
        if p_in_m is not None:
            meta.input_price_per_m = p_in_m
        if p_out_m is not None:
            meta.output_price_per_m = p_out_m
        if created_dt and (meta.release_date is None or created_dt < meta.release_date):
            meta.release_date = created_dt
        meta.tool_calling = meta.tool_calling or ("tools" in params_supported or "tool_choice" in params_supported)
        meta.structured_output = meta.structured_output or ("structured_outputs" in params_supported or "response_format" in params_supported)
        meta.reasoning_mode = meta.reasoning_mode or ("reasoning" in params_supported or "include_reasoning" in params_supported)
        meta.vision_in = meta.vision_in or ("image" in in_mods or "file" in in_mods)
        meta.audio_in = meta.audio_in or ("audio" in in_mods)
        meta.video_in = meta.video_in or ("video" in in_mods)
        count += 1
    log.info("OpenRouter ingested %d active text models.", count)


def ingest_models_dev(registry: Dict[str, ModelMetadata]) -> None:
    log.info("Fetching Models.dev catalog...")
    try:
        resp = SESSION.get(MODELS_DEV_URL, timeout=30)
        resp.raise_for_status()
        providers = resp.json()
    except Exception as exc:
        log.warning("Models.dev fetch failed: %s", exc)
        return

    count = 0
    if not isinstance(providers, dict):
        return
    for prov_id, prov_obj in providers.items():
        if not isinstance(prov_obj, dict):
            continue
        models_map = prov_obj.get("models") or {}
        if not isinstance(models_map, dict):
            continue
        for m_id, m_obj in models_map.items():
            if not isinstance(m_obj, dict) or m_obj.get("status") == "deprecated":
                continue
            mods = m_obj.get("modalities") or {}
            out_mods = mods.get("output") or ["text"]
            in_mods = {str(x).lower() for x in (mods.get("input") or ["text"])}
            if "text" not in out_mods or "text" not in in_mods:
                continue

            raw_disp = m_obj.get("name") or m_id
            canon, _ = resolve_canonical(m_id, registry)
            if canon not in registry and raw_disp != m_id:
                c_disp, _ = resolve_canonical(raw_disp, registry)
                if c_disp in registry:
                    canon = c_disp

            meta = ensure_registered(canon, raw_disp, registry, "models.dev")

            inferred_org = normalize_org(prov_obj.get("name") or prov_id, f"{m_id} {raw_disp}")
            if inferred_org and not meta.organization:
                meta.organization = inferred_org
                meta.region = normalize_region("", meta.organization)

            meta.providers.add(prov_id)
            cost = m_obj.get("cost") or {}
            limit = m_obj.get("limit") or {}
            rel_dt = parse_date(m_obj.get("release_date"))

            if m_obj.get("open_weights") is True:
                meta.open_weights = True
            if m_obj.get("tool_call") is True:
                meta.tool_calling = True
            if m_obj.get("structured_output") is True:
                meta.structured_output = True
            if m_obj.get("reasoning"):
                meta.reasoning_mode = True
            if "image" in in_mods or "pdf" in in_mods or "file" in in_mods:
                meta.vision_in = True
            if "audio" in in_mods:
                meta.audio_in = True
            if "video" in in_mods:
                meta.video_in = True
            if limit.get("context") and meta.context_length is None:
                meta.context_length = int(limit["context"])
            if limit.get("output") and meta.max_output_tokens is None:
                meta.max_output_tokens = int(limit["output"])
            if meta.input_price_per_m is None and safe_float(cost.get("input")) is not None:
                meta.input_price_per_m = safe_float(cost.get("input"))
            if meta.output_price_per_m is None and safe_float(cost.get("output")) is not None:
                meta.output_price_per_m = safe_float(cost.get("output"))
            if rel_dt and (meta.release_date is None or rel_dt < meta.release_date):
                meta.release_date = rel_dt
            count += 1
    log.info("Models.dev enriched/added %d model entries.", count)


def ingest_epoch_models(registry: Dict[str, ModelMetadata]) -> None:
    log.info("Fetching Epoch AI model metadata CSV...")
    try:
        resp = SESSION.get(EPOCH_MODELS_CSV_URL, timeout=45)
        resp.raise_for_status()
        df = pd.read_csv(io.BytesIO(resp.content), low_memory=False)
    except Exception as exc:
        log.warning("Epoch AI all_ai_models.csv fetch failed: %s", exc)
        return

    matched = 0
    for _, row in df.iterrows():
        domain = str(row.get("Domain", "")).lower()
        if domain and "language" not in domain and "multimodal" not in domain and "vision" not in domain:
            continue
        raw_name = str(row.get("Model", "")).strip()
        if not raw_name or raw_name.lower() == "nan":
            continue
        rel_dt = parse_date(row.get("Publication date"))
        if rel_dt and rel_dt.year < 2022:
            continue

        canon, _ = resolve_canonical(raw_name, registry)
        meta = ensure_registered(canon, raw_name, registry, "epoch_models")

        org = normalize_org(str(row.get("Organization") or ""), raw_name)
        if org:
            meta.organization = org
        reg = normalize_region(str(row.get("Country (of organization)") or ""), meta.organization)
        if reg:
            meta.region = reg
        if rel_dt and (meta.release_date is None or rel_dt < meta.release_date):
            meta.release_date = rel_dt

        access = str(row.get("Model accessibility") or "").lower()
        if "open" in access:
            meta.open_weights = True
        p_tot = safe_float(row.get("Parameters"))
        p_act = safe_float(row.get("Active parameters"))
        flops = safe_float(row.get("Training compute (FLOP)"))
        if p_tot:
            meta.params_total = p_tot
        if p_act:
            meta.params_active = p_act
        elif p_tot and meta.params_active is None:
            meta.params_active = p_tot
        if flops:
            meta.training_flops = flops
        matched += 1
    log.info("Epoch AI models metadata processed (%d modern language models).", matched)


# ---------------------------------------------------------------------------
# Layer B Ingestion: Benchmarks & Blind Human Preference
# ---------------------------------------------------------------------------
def _classify_epoch_axis(bench_name: str, source_file: str) -> str:
    txt = f"{bench_name} {source_file}".lower()
    if any(k in txt for k in ("swe", "code", "aider", "polyglot", "mirrorcode", "ale_bench", "algotune", "gso", "cursor", "humaneval", "mbpp")):
        return "coding"
    if any(k in txt for k in ("terminal", "osworld", "agent", "browser", "webarena", "tau", "gaia")):
        return "agentic"
    if any(k in txt for k in ("arena", "chatbot", "ifeval", "instruction", "eq_bench", "writing")):
        return "alignment"
    return "reasoning"


def ingest_epoch_benchmarks(
    registry: Dict[str, ModelMetadata],
    observations: List[Observation],
) -> None:
    log.info("Fetching Epoch AI Benchmarking Hub ZIP...")
    try:
        resp = SESSION.get(EPOCH_BENCH_ZIP_URL, timeout=60)
        resp.raise_for_status()
        zf = zipfile.ZipFile(io.BytesIO(resp.content))
    except Exception as exc:
        log.warning("Epoch benchmark_data.zip fetch failed: %s", exc)
        return

    names_in_zip = set(zf.namelist())
    meta_rows: List[Dict[str, Any]] = []
    if "benchmark_metadata.csv" in names_in_zip:
        with zf.open("benchmark_metadata.csv") as fh:
            meta_rows = pd.read_csv(fh).to_dict(orient="records")
    else:
        for fname in sorted(names_in_zip):
            if fname.endswith(".csv") and "eci" not in fname.lower() and "metadata" not in fname.lower():
                meta_rows.append({"benchmark": fname[:-4], "source_file": fname})

    added = 0
    for bmeta in meta_rows:
        source_file = str(bmeta.get("source_file") or "").strip()
        if not source_file or source_file not in names_in_zip:
            continue
        if source_file in {"scicode_external.csv", "webdev_arena_external.csv"}:
            continue
        superseded = str(bmeta.get("superseded_by") or "").strip()
        if superseded and superseded.lower() != "nan":
            continue

        bench_id = source_file[:-4]
        is_external = source_file.endswith("_external.csv")
        tier = 2 if is_external else 1
        axis = _classify_epoch_axis(str(bmeta.get("benchmark", "")), source_file)
        score_col_hint = str(bmeta.get("score_column") or "").strip()
        scale_hint = str(bmeta.get("scale") or "").lower()
        baseline = safe_float(bmeta.get("random_baseline")) or 0.0
        ceiling = safe_float(bmeta.get("score_ceiling"))
        bench_rel_dt = parse_date(bmeta.get("release_date"))

        try:
            with zf.open(source_file) as fh:
                bdf = pd.read_csv(fh, low_memory=False)
        except Exception:
            continue
        if bdf.empty:
            continue

        model_col = next(
            (c for c in ("Model version", "model_version", "Model", "model", "Display name") if c in bdf.columns),
            None,
        )
        if not model_col:
            continue

        score_col = score_col_hint if (score_col_hint and score_col_hint in bdf.columns) else None
        if not score_col:
            score_col = next(
                (c for c in bdf.columns if any(k in c.lower() for k in ("score", "mean", "resolved", "accuracy", "pass"))),
                None,
            )
        if not score_col:
            continue

        col_nums = pd.to_numeric(bdf[score_col], errors="coerce").dropna()
        if col_nums.empty:
            continue
        col_max = float(col_nums.max())
        col_med = float(col_nums.median())
        col_std = float(col_nums.std()) if len(col_nums) > 1 else 1.0

        use_minmax = ceiling is not None and ceiling > baseline
        use_pct = (not use_minmax) and ("percent" in scale_hint or "100" in scale_hint or (1.05 < col_max <= 105.0))
        use_z_logistic = (not use_minmax) and (not use_pct) and (col_max > 105.0)

        src_link_col = next((c for c in ("Source link", "Source", "source_url") if c in bdf.columns), None)
        seen_best: Dict[Tuple[str, str], Observation] = {}

        for _, row in bdf.iterrows():
            if src_link_col:
                src_txt = str(row.get(src_link_col) or "").lower()
                if "artificialanalysis.ai" in src_txt or "lmarena.ai" in src_txt or "arena.ai" in src_txt:
                    continue

            raw_m = str(row.get(model_col) or "").strip()
            if not raw_m or raw_m.lower() == "nan":
                continue
            val = safe_float(row.get(score_col))
            if val is None:
                continue

            if use_minmax:
                norm = (val - baseline) / (ceiling - baseline)
            elif use_pct:
                norm = val / 100.0
            elif use_z_logistic:
                norm = float(expit((val - col_med) / max(col_std, 1e-6)))
            else:
                norm = val
            norm = float(np.clip(norm, 0.001, 0.999))

            canon, variant = resolve_canonical(raw_m, registry)
            if canon.endswith("-fallback"):
                continue
            ensure_registered(canon, raw_m, registry, "epoch_benchmarks")

            obs = Observation(
                raw_model_name=raw_m,
                canonical_id=canon,
                variant_tag=variant,
                benchmark_id=f"epoch:{bench_id}",
                axis=axis,
                score=norm,
                provenance_tier=tier,
                source_name="epoch_ai",
                bench_release_date=bench_rel_dt,
                obs_date=parse_date(row.get("Started at") or row.get("Release date") or row.get("Date")),
                stderr=safe_float(row.get("stderr") or row.get("StdErr")),
                is_static=is_external,
            )
            key = (canon, variant)
            if key not in seen_best or obs.score > seen_best[key].score:
                seen_best[key] = obs

        observations.extend(seen_best.values())
        added += len(seen_best)
    log.info("Epoch AI benchmarks ingested %d model-benchmark observations.", added)


def ingest_lmarena(
    registry: Dict[str, ModelMetadata],
    observations: List[Observation],
    arena_scores: Dict[str, Dict[str, float]],
) -> None:
    log.info("Fetching LMArena Style-Controlled, WebDev & Agent Parquet datasets...")
    urls = [
        ("text_sc", LMARENA_TEXT_SC_PARQUET_URL),
        ("vision_sc", LMARENA_VISION_SC_PARQUET_URL),
        ("webdev", LMARENA_WEBDEV_PARQUET_URL),
        ("agent", LMARENA_AGENT_PARQUET_URL),
    ]
    total = 0
    for tag, url in urls:
        try:
            resp = SESSION.get(url, timeout=45)
            resp.raise_for_status()
            df = pd.read_parquet(io.BytesIO(resp.content))
        except Exception as exc:
            log.warning("LMArena %s fetch failed: %s", tag, exc)
            continue
        if df.empty:
            continue

        cat_to_axis = {
            "overall": "alignment",
            "hard_prompts": "reasoning",
            "math": "reasoning",
            "coding": "coding",
        }
        has_cat_col = "category" in df.columns
        has_overall = has_cat_col and ("overall" in set(df["category"].astype(str).str.lower()))
        has_votes = "vote_count" in df.columns and df["vote_count"].notna().any()

        ratings_num = pd.to_numeric(df.get("rating"), errors="coerce").dropna() if "rating" in df.columns else pd.Series(dtype=float)
        if ratings_num.empty:
            continue

        if tag in {"text_sc", "vision_sc"}:
            center, scale = 1250.0, 173.7178
        else:
            center = float(ratings_num.median())
            scale = max(float(ratings_num.std()), 1.0) * 1.15

        for _, row in df.iterrows():
            cat = str(row.get("category") or "overall").lower() if has_cat_col else "overall"
            if tag == "text_sc" and cat not in cat_to_axis:
                continue
            if tag == "vision_sc" and has_overall and cat != "overall":
                continue
            if tag in {"webdev", "agent"} and has_overall and cat != "overall":
                continue

            raw_m = str(row.get("model_name") or "").strip()
            rating = safe_float(row.get("rating"))
            votes = safe_float(row.get("vote_count")) if has_votes else None
            if not raw_m or rating is None:
                continue
            if has_votes and votes is not None and votes < 100:
                continue

            canon, variant = resolve_canonical(raw_m, registry)
            meta = ensure_registered(canon, raw_m, registry, "lmarena_sc")
            if not meta.organization and row.get("organization"):
                meta.organization = normalize_org(str(row.get("organization")), raw_m)
                meta.region = normalize_region("", meta.organization)
            lic = str(row.get("license") or "").lower()
            if any(x in lic for x in ("apache", "mit", "llama", "open", "gemma", "qwen")):
                meta.open_weights = True
            if tag == "vision_sc":
                meta.vision_in = True

            prob = float(np.clip(expit((rating - center) / scale), 0.005, 0.995))
            lower = safe_float(row.get("rating_lower"))
            upper = safe_float(row.get("rating_upper"))
            ci_half = ((upper - lower) / 2.0) if (lower is not None and upper is not None) else None

            if tag == "text_sc":
                axis = cat_to_axis[cat]
            elif tag == "vision_sc":
                axis = "alignment"
            elif tag == "webdev":
                axis = "coding"
            else:
                axis = "agentic"

            observations.append(
                Observation(
                    raw_model_name=raw_m,
                    canonical_id=canon,
                    variant_tag=variant,
                    benchmark_id=f"lmarena:{tag}:{cat}",
                    axis=axis,
                    score=prob,
                    provenance_tier=1,
                    source_name="lmarena_sc",
                    obs_date=parse_date(row.get("leaderboard_publish_date")),
                    stderr=(ci_half / scale) if ci_half is not None else None,
                    is_static=False,
                )
            )
            if tag == "text_sc" and cat == "overall":
                v_num = votes or 0.0
                prev = arena_scores.get(canon)
                if prev is None or v_num >= prev["votes"]:
                    arena_scores[canon] = {
                        "rating": rating,
                        "votes": v_num,
                        "ci_half": ci_half if ci_half is not None else 15.0,
                    }
            total += 1
    log.info("LMArena ingested %d leaderboard observations.", total)


def _discover_livebench_release() -> Optional[str]:
    try:
        html = SESSION.get(LIVEBENCH_HOME_URL, timeout=20).text
        m_direct = re.search(r"data/(20\d{6})/table\.csv", html)
        if m_direct:
            return m_direct.group(1)
        m_js = re.search(r'src="(/static/js/main\.[^"]+\.js)"', html)
        if m_js:
            js_txt = SESSION.get(f"https://livebench.ai{m_js.group(1)}", timeout=25).text
            m_rel = re.findall(r"(202[5-9]\d{4})", js_txt)
            for cand in sorted(set(m_rel), reverse=True):
                if SESSION.head(f"https://livebench.ai/data/{cand}/table.csv", timeout=10).status_code == 200:
                    return cand
    except Exception:
        pass
    for cand in ("20261106", "20261025", "20260915", "20260625"):
        try:
            if SESSION.head(f"https://livebench.ai/data/{cand}/table.csv", timeout=8).status_code == 200:
                return cand
        except Exception:
            continue
    return None


def ingest_livebench(
    registry: Dict[str, ModelMetadata],
    observations: List[Observation],
) -> None:
    log.info("Discovering latest LiveBench 2.0 release...")
    rel = _discover_livebench_release()
    if not rel:
        log.warning("Could not discover LiveBench release; skipping LiveBench.")
        return

    try:
        csv_resp = SESSION.get(f"https://livebench.ai/data/{rel}/table.csv", timeout=30)
        csv_resp.raise_for_status()
        df = pd.read_csv(io.BytesIO(csv_resp.content))
        cat_resp = SESSION.get(f"https://livebench.ai/data/{rel}/categories.json", timeout=20)
        cats_json = cat_resp.json() if cat_resp.status_code == 200 else {}
    except Exception as exc:
        log.warning("LiveBench %s fetch failed: %s", rel, exc)
        return

    rel_dt = parse_date(rel)
    suite_to_axis = {
        "reasoning": "reasoning",
        "math": "reasoning",
        "mathematics": "reasoning",
        "research": "reasoning",
        "data_analysis": "agentic",
        "data analysis": "agentic",
        "coding": "coding",
        "agentic_coding": "coding",
        "long_agentic": "agentic",
        "long agentic": "agentic",
        "browser": "agentic",
        "design": "alignment",
        "instruction_following": "alignment",
        "language": "alignment",
    }

    model_col = "model" if "model" in df.columns else df.columns[0]
    lower_cols = {c.lower().replace(" ", "_"): c for c in df.columns}
    added = 0

    for _, row in df.iterrows():
        raw_m = str(row.get(model_col) or "").strip()
        if not raw_m or raw_m.lower() == "nan":
            continue
        canon, variant = resolve_canonical(raw_m, registry)
        ensure_registered(canon, raw_m, registry, "livebench")

        matched_suite = False
        for suite_key, axis in suite_to_axis.items():
            norm_key = suite_key.replace(" ", "_")
            if norm_key in lower_cols:
                val = safe_float(row.get(lower_cols[norm_key]))
                if val is not None:
                    score = float(np.clip(val / 100.0 if val > 1.0 else val, 0.001, 0.999))
                    observations.append(
                        Observation(
                            raw_model_name=raw_m,
                            canonical_id=canon,
                            variant_tag=variant,
                            benchmark_id=f"livebench:{norm_key}",
                            axis=axis,
                            score=score,
                            provenance_tier=1,
                            source_name="livebench",
                            bench_release_date=rel_dt,
                            obs_date=rel_dt,
                            is_static=False,
                        )
                    )
                    added += 1
                    matched_suite = True

        if not matched_suite and isinstance(cats_json, dict):
            for cat_name, tasks in cats_json.items():
                if cat_name.startswith("_") or not isinstance(tasks, list):
                    continue
                vals = [safe_float(row.get(t)) for t in tasks if t in df.columns]
                vals = [v for v in vals if v is not None]
                if vals:
                    mean_v = float(np.mean(vals))
                    score = float(np.clip(mean_v / 100.0 if mean_v > 1.0 else mean_v, 0.001, 0.999))
                    axis = suite_to_axis.get(cat_name.lower().replace(" ", "_"), "reasoning")
                    observations.append(
                        Observation(
                            raw_model_name=raw_m,
                            canonical_id=canon,
                            variant_tag=variant,
                            benchmark_id=f"livebench:{cat_name.lower()}",
                            axis=axis,
                            score=score,
                            provenance_tier=1,
                            source_name="livebench",
                            bench_release_date=rel_dt,
                            obs_date=rel_dt,
                            is_static=False,
                        )
                    )
                    added += 1

    log.info("LiveBench (%s) ingested %d suite observations.", rel, added)


def ingest_aider_polyglot(
    registry: Dict[str, ModelMetadata],
    observations: List[Observation],
) -> None:
    log.info("Fetching Aider Polyglot YAML...")
    try:
        resp = SESSION.get(AIDER_POLYGLOT_YML_URL, timeout=30)
        resp.raise_for_status()
        entries = yaml.safe_load(resp.text) or []
    except Exception as exc:
        log.warning("Aider Polyglot fetch failed: %s", exc)
        return

    seen: Dict[Tuple[str, str], Observation] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_m = str(entry.get("model") or "").strip()
        pr2 = safe_float(entry.get("pass_rate_2"))
        if not raw_m or pr2 is None:
            continue
        canon, variant = resolve_canonical(raw_m, registry)
        ensure_registered(canon, raw_m, registry, "aider_polyglot")

        obs = Observation(
            raw_model_name=raw_m,
            canonical_id=canon,
            variant_tag=variant,
            benchmark_id="aider:polyglot",
            axis="coding",
            score=float(np.clip(pr2 / 100.0, 0.001, 0.999)),
            provenance_tier=1,
            source_name="aider_polyglot",
            obs_date=parse_date(entry.get("date")),
            is_static=False,
        )
        key = (canon, variant)
        if key not in seen or obs.score > seen[key].score:
            seen[key] = obs
    observations.extend(seen.values())
    log.info("Aider Polyglot ingested %d coding observations.", len(seen))


def ingest_swebench_official(
    registry: Dict[str, ModelMetadata],
    observations: List[Observation],
) -> None:
    log.info("Fetching SWE-bench official leaderboards.json...")
    try:
        resp = SESSION.get(SWEBENCH_JSON_URL, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        log.warning("SWE-bench JSON fetch failed: %s", exc)
        return

    boards = payload.get("leaderboards", []) if isinstance(payload, dict) else []
    verified_board = next(
        (b for b in boards if str(b.get("name", "")).lower() == "verified"),
        None,
    )
    if not verified_board:
        return

    bench_rel_dt = dt.datetime(2024, 8, 13, tzinfo=UTC)
    best_by_model: Dict[Tuple[str, int], Observation] = {}
    for row in verified_board.get("results", []):
        raw_name = str(row.get("name") or "").strip()
        res = safe_float(row.get("resolved"))
        if not raw_name or res is None:
            continue

        model_part = raw_name.split("+", 1)[-1].strip() if "+" in raw_name else raw_name
        checked = bool(row.get("checked"))
        tier = 2 if checked else 3

        canon, variant = resolve_canonical(model_part, registry)
        if checked:
            ensure_registered(canon, model_part, registry, "swebench_official")

        obs = Observation(
            raw_model_name=raw_name,
            canonical_id=canon,
            variant_tag=variant,
            benchmark_id="swebench:verified",
            axis="coding",
            score=float(np.clip(res / 100.0 if res > 1.0 else res, 0.001, 0.999)),
            provenance_tier=tier,
            source_name="swebench_official",
            bench_release_date=bench_rel_dt,
            obs_date=parse_date(row.get("date")),
            is_static=True,
        )
        key = (canon, tier)
        if key not in best_by_model or obs.score > best_by_model[key].score:
            best_by_model[key] = obs

    observations.extend(best_by_model.values())
    log.info("SWE-bench Verified ingested %d observations (Tier 2 & Tier 3).", len(best_by_model))


def ingest_hf_unverified_claims(
    registry: Dict[str, ModelMetadata],
    observations: List[Observation],
    max_boards: int = 15,
) -> None:
    log.info("Sampling Hugging Face benchmark leaderboards for claim auditing...")
    try:
        ds_resp = SESSION.get(HF_OFFICIAL_DATASETS_URL, timeout=20)
        ds_resp.raise_for_status()
        ds_list = ds_resp.json()
    except Exception as exc:
        log.warning("HF datasets listing failed: %s", exc)
        return

    added = 0
    boards_sampled = 0
    for ds_obj in ds_list:
        if boards_sampled >= max_boards:
            break
        ds_id = ds_obj.get("id")
        if not ds_id:
            continue
        url = f"https://huggingface.co/api/datasets/{ds_id}/leaderboard?base_model=false"
        try:
            lb_resp = SESSION.get(url, timeout=15)
            if lb_resp.status_code != 200:
                continue
            payload = lb_resp.json()
            if isinstance(payload, dict):
                rows = payload.get("entries") or payload.get("leaderboard") or payload.get("rows") or []
            elif isinstance(payload, list):
                rows = payload
            else:
                continue
            if not rows:
                continue
        except Exception:
            continue

        axis = _classify_epoch_axis(ds_id, ds_id)
        board_added = 0
        for r in rows:
            if not isinstance(r, dict) or r.get("lower_is_better") is True:
                continue
            raw_m = str(r.get("modelId") or r.get("model_id") or r.get("model") or "").strip()
            val = safe_float(r.get("value") if "value" in r else r.get("score"))
            if not raw_m or val is None or val < 0 or val > 100.0:
                continue

            is_verified = bool(r.get("verified"))
            tier = 2 if is_verified else 3
            score = float(np.clip(val / 100.0 if val > 1.0 else val, 0.001, 0.999))
            canon, variant = resolve_canonical(raw_m, registry)

            if tier == 2:
                ensure_registered(canon, raw_m, registry, "huggingface_lb")
            elif canon not in registry:
                continue

            observations.append(
                Observation(
                    raw_model_name=raw_m,
                    canonical_id=canon,
                    variant_tag=variant,
                    benchmark_id=f"hf:{ds_id}",
                    axis=axis,
                    score=score,
                    provenance_tier=tier,
                    source_name="huggingface_lb",
                    is_static=True,
                )
            )
            board_added += 1
        if board_added > 0:
            boards_sampled += 1
            added += board_added

    log.info("Hugging Face leaderboard audit collected %d entries across %d boards.", added, boards_sampled)


# ---------------------------------------------------------------------------
# Mathematical Core: Hierarchical 2PL Bayesian IRT & Anti-Benchmaxxing
# ---------------------------------------------------------------------------
def collapse_variants(obs_list: List[Observation]) -> List[Observation]:
    priority = {
        "default": 6, "high": 5, "xhigh": 4, "64k": 4, "32k": 4, "128k": 4, "59k": 4, "48k": 4,
        "promax": 3, "max": 3, "medium": 3, "16k": 3, "24k": 3, "27k": 3, "15k": 3, "12k": 3,
        "thinking": 3, "unknown": 2, "prounknown": 2, "proxhigh": 2, "8k": 2,
        "low": 1, "minimal": 1, "2k": 0, "1k": 0, "none": -1, "non-thinking": -1, "no-think": -1, "nothink": -1,
    }
    grouped: Dict[Tuple[str, str, int], List[Observation]] = {}
    for o in obs_list:
        grouped.setdefault((o.canonical_id, o.benchmark_id, o.provenance_tier), []).append(o)

    collapsed: List[Observation] = []
    for grp in grouped.values():
        grp_sorted = sorted(
            grp,
            key=lambda x: (priority.get(x.variant_tag, 2), x.score),
            reverse=True,
        )
        collapsed.append(grp_sorted[0])
    return collapsed


def compute_temporal_weight(obs: Observation, registry: Dict[str, ModelMetadata]) -> float:
    if not obs.is_static:
        return 1.0
    meta = registry.get(obs.canonical_id)
    rel_m = meta.release_date if meta else None
    rel_b = obs.bench_release_date
    if rel_m and rel_b:
        delta_months = max(0.0, (rel_m - rel_b).days / 30.4375)
        return float(math.exp(-TEMPORAL_DECAY_KAPPA * delta_months))
    return 0.70


def compute_precision_weight(obs: Observation) -> float:
    if obs.source_name == "lmarena_sc" and obs.stderr and obs.stderr > 0:
        cap = 2.4 if obs.benchmark_id == "lmarena:text_sc:overall" else 1.5
        return float(np.clip(0.025 / (obs.stderr ** 2), 1.0, cap))
    if obs.stderr and obs.stderr > 0:
        return float(np.clip(0.015 / (obs.stderr ** 2), 0.80, 1.35))
    return 1.0


def fit_2pl_irt(
    obs: List[Observation],
    weights: np.ndarray,
    fixed_theta: Optional[Dict[str, float]] = None,
    prior_mean_map: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]:
    if not obs:
        return {}, {}

    models = sorted({o.canonical_id for o in obs if (fixed_theta is None or o.canonical_id not in fixed_theta)})
    all_models = sorted({o.canonical_id for o in obs})
    benches = sorted({o.benchmark_id for o in obs})

    n_m = len(models)
    n_b = len(benches)
    if n_b == 0:
        return {}, {}

    m_to_idx = {m: i for i, m in enumerate(models)}
    b_to_idx = {b: i for i, b in enumerate(benches)}

    obs_y = np.array([o.score for o in obs], dtype=np.float64)
    obs_w = weights.astype(np.float64)
    obs_b = np.array([b_to_idx[o.benchmark_id] for o in obs], dtype=np.int32)

    is_free_m = np.array([o.canonical_id in m_to_idx for o in obs], dtype=bool)
    obs_m_free = np.array([m_to_idx.get(o.canonical_id, -1) for o in obs], dtype=np.int32)
    obs_theta_fixed = np.array(
        [fixed_theta.get(o.canonical_id, 0.0) if fixed_theta else 0.0 for o in obs],
        dtype=np.float64,
    )

    prior_mu_vec = np.array(
        [prior_mean_map.get(m, 0.0) if prior_mean_map else 0.0 for m in models],
        dtype=np.float64,
    )
    prior_sigma_theta = 1.30 if prior_mean_map else 2.20
    prior_prec_theta = 1.0 / (prior_sigma_theta ** 2)
    prior_prec_log_alpha = 1.0 / (0.45 ** 2)
    prior_prec_delta = 1.0 / (2.2 ** 2)

    x0 = np.zeros(n_m + 2 * n_b, dtype=np.float64)
    if n_m > 0 and prior_mean_map:
        x0[:n_m] = prior_mu_vec
    bounds = [(-8.0, 8.0)] * n_m + [(-1.5, 1.5)] * n_b + [(-8.0, 8.0)] * n_b

    def neg_log_post(x: np.ndarray) -> Tuple[float, np.ndarray]:
        theta_free = x[:n_m]
        log_alpha = x[n_m : n_m + n_b]
        alpha = np.exp(log_alpha)
        delta = x[n_m + n_b :]

        theta_obs = (
            np.where(is_free_m, theta_free[np.maximum(obs_m_free, 0)], obs_theta_fixed)
            if n_m > 0
            else obs_theta_fixed
        )

        a_obs = alpha[obs_b]
        d_obs = delta[obs_b]
        logits = np.clip(a_obs * (theta_obs - d_obs), -15.0, 15.0)
        p = expit(logits)

        nll = -np.sum(obs_w * (obs_y * np.log(p + 1e-12) + (1.0 - obs_y) * np.log(1.0 - p + 1e-12)))
        nlp = (
            (0.5 * prior_prec_theta * np.sum((theta_free - prior_mu_vec) ** 2) if n_m > 0 else 0.0)
            + 0.5 * prior_prec_log_alpha * np.sum(log_alpha ** 2)
            + 0.5 * prior_prec_delta * np.sum(delta ** 2)
        )
        diff = obs_w * (p - obs_y)

        g_delta = np.zeros(n_b, dtype=np.float64)
        np.add.at(g_delta, obs_b, -diff * a_obs)
        g_delta += prior_prec_delta * delta

        g_log_alpha = np.zeros(n_b, dtype=np.float64)
        np.add.at(g_log_alpha, obs_b, diff * a_obs * (theta_obs - d_obs))
        g_log_alpha += prior_prec_log_alpha * log_alpha

        if n_m > 0:
            g_theta = np.zeros(n_m, dtype=np.float64)
            if np.any(is_free_m):
                np.add.at(g_theta, obs_m_free[is_free_m], diff[is_free_m] * a_obs[is_free_m])
            g_theta += prior_prec_theta * (theta_free - prior_mu_vec)
            grad = np.concatenate([g_theta, g_log_alpha, g_delta])
        else:
            grad = np.concatenate([g_log_alpha, g_delta])

        return float(nll + nlp), grad

    res = minimize(
        neg_log_post,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 600, "ftol": 1e-9},
    )

    theta_est = res.x[:n_m]
    alpha_est = np.exp(res.x[n_m : n_m + n_b])
    delta_est = res.x[n_m + n_b :]

    if n_m > 0:
        theta_obs_final = np.where(is_free_m, theta_est[np.maximum(obs_m_free, 0)], obs_theta_fixed)
        p_final = expit(np.clip(alpha_est[obs_b] * (theta_obs_final - delta_est[obs_b]), -15.0, 15.0))
        fisher = obs_w * (alpha_est[obs_b] ** 2) * p_final * (1.0 - p_final)
        prec_m = np.full(n_m, prior_prec_theta, dtype=np.float64)
        if np.any(is_free_m):
            np.add.at(prec_m, obs_m_free[is_free_m], fisher[is_free_m])
        std_est = 1.0 / np.sqrt(np.maximum(prec_m, 1e-6))
    else:
        std_est = np.zeros(0, dtype=np.float64)

    shift = float(np.mean(theta_est)) if (fixed_theta is None and prior_mean_map is None and n_m > 0) else 0.0
    model_post: Dict[str, Tuple[float, float]] = {}
    for m, idx in m_to_idx.items():
        model_post[m] = (float(theta_est[idx] - shift), float(std_est[idx]))
    if fixed_theta:
        for m in all_models:
            if m in fixed_theta and m not in model_post:
                model_post[m] = (float(fixed_theta[m]), 0.35)

    bench_params = {
        b: (float(alpha_est[i]), float(delta_est[i] - shift))
        for i, b in enumerate(benches)
    }
    return model_post, bench_params


def z_to_score_100(z: float, scale: float = 2.2) -> float:
    return round(float(50.0 + 50.0 * math.tanh(z / scale)), 2)


def is_junk_community_entry(canon: str, meta: ModelMetadata) -> bool:
    low = f"{canon} {meta.display_name}".lower()
    return any(
        tok in low
        for tok in ("-gguf", "-mlx-", "-awq", "-gptq", "minilm", "-ocr", "paddleocr", "lightonocr", "surya-ocr", "chandra-ocr")
    )


def compute_context_score_2026(ctx_tokens: Optional[int], max_out_tokens: Optional[int]) -> float:
    """
    Late-2026 context curve:
      128k  -> ~26 (legacy/cramped)
      256k  -> ~50 (workstation/mid-tier)
      512k  -> ~72 (solid)
      1M    -> ~84-89 (modern flagship standard, weighted with >=64k decode budget)
      2M+   -> ~95+ (ultra-long frontier)
    """
    if not ctx_tokens or ctx_tokens < 4096:
        return 0.0
    u = math.log2(ctx_tokens / 262_144.0)
    in_norm = float(expit(0.95 * u))
    out_bonus = 0.0
    if max_out_tokens and max_out_tokens >= 32_768:
        out_bonus = min(1.0, math.log2(max_out_tokens / 16_384.0) / math.log2(1_048_576 / 16_384.0))
    return round(min(100.0, 92.0 * in_norm + 8.0 * out_bonus), 2)


def compute_capabilities_score_2026(meta: ModelMetadata) -> float:
    """
    2026 capability readiness: treats tools/JSON as baseline while rewarding
    controllable thinking, long-decode headroom (>=64k), and native omni-modality.
    """
    long_decode = bool(meta.max_output_tokens and meta.max_output_tokens >= 65_536)
    pts = (
        (20.0 if meta.tool_calling else 0.0)
        + (15.0 if meta.structured_output else 0.0)
        + (20.0 if meta.reasoning_mode else 0.0)
        + (15.0 if meta.vision_in else 0.0)
        + (8.0 if meta.audio_in else 0.0)
        + (7.0 if meta.video_in else 0.0)
        + (10.0 if long_decode else 0.0)
        + (5.0 if meta.endpoints_active else 0.0)
    )
    return round(min(100.0, pts), 2)


def build_rankings(
    registry: Dict[str, ModelMetadata],
    raw_observations: List[Observation],
    arena_scores: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    obs_all = collapse_variants(raw_observations)

    tier1_obs = [o for o in obs_all if o.provenance_tier == 1]
    tier2_obs = [o for o in obs_all if o.provenance_tier == 2]
    tier3_obs = [o for o in obs_all if o.provenance_tier == 3]

    if not tier1_obs:
        raise RuntimeError("No Tier-1 observations ingested; cannot calibrate ranking engine.")

    log.info("Stage 1: Fitting Tier-1 anchor IRT across %d observations...", len(tier1_obs))
    w_t1 = np.array([compute_precision_weight(o) for o in tier1_obs], dtype=np.float64)
    t1_post, _ = fit_2pl_irt(tier1_obs, w_t1)
    t1_theta_map = {m: tup[0] for m, tup in t1_post.items()}

    log.info("Stage 2: Auditing Tier-2 (%d) and Tier-3 (%d) claims...", len(tier2_obs), len(tier3_obs))
    audit_obs = tier2_obs + tier3_obs
    audit_bench_params: Dict[str, Tuple[float, float]] = {}

    if audit_obs:
        anchor_obs = [o for o in audit_obs if o.canonical_id in t1_theta_map]
        if anchor_obs:
            w_anchor = np.array([compute_temporal_weight(o, registry) for o in anchor_obs], dtype=np.float64)
            _, audit_bench_params = fit_2pl_irt(anchor_obs, w_anchor, fixed_theta=t1_theta_map)

    model_t2_residuals: Dict[str, List[float]] = {}
    model_t3_residuals: Dict[str, List[float]] = {}
    capped_t2_obs: List[Observation] = []
    capped_t2_weights: List[float] = []

    for o in audit_obs:
        t_weight = compute_temporal_weight(o, registry)
        base_tier_w = 0.45 if o.provenance_tier == 2 else 0.0

        if o.canonical_id in t1_theta_map and o.benchmark_id in audit_bench_params:
            alpha_b, delta_b = audit_bench_params[o.benchmark_id]
            pred = float(expit(alpha_b * (t1_theta_map[o.canonical_id] - delta_b)))
            tau = max(0.06, math.sqrt(pred * (1.0 - pred)) * 0.45)
            z_res = (o.score - pred) / tau

            if o.provenance_tier == 2:
                model_t2_residuals.setdefault(o.canonical_id, []).append(z_res)
            else:
                model_t3_residuals.setdefault(o.canonical_id, []).append(z_res)

            if o.provenance_tier == 2:
                if z_res > 1.8:
                    psi = math.exp(-0.5 * ((z_res - 1.8) ** 2))
                    capped_score = float(np.clip(pred + 1.8 * tau, 0.001, 0.999))
                    capped_o = Observation(**{**o.__dict__, "score": capped_score})
                    capped_t2_obs.append(capped_o)
                    capped_t2_weights.append(base_tier_w * t_weight * psi)
                else:
                    capped_t2_obs.append(o)
                    capped_t2_weights.append(base_tier_w * t_weight)
        elif o.provenance_tier == 2:
            capped_t2_obs.append(o)
            capped_t2_weights.append(base_tier_w * t_weight * 0.5)

    obs_t12_models = {o.canonical_id for o in (tier1_obs + tier2_obs)}
    all_candidates = sorted(
        m for m in (set(registry.keys()) | obs_t12_models)
        if not m.endswith("-fallback") and (
            (m in obs_t12_models) or (
                m in registry
                and bool(registry[m].catalog_sources & {"openrouter", "epoch_models"})
                and not is_junk_community_entry(m, registry[m])
            )
        )
    )

    static_mean_by_m: Dict[str, List[float]] = {}
    for o in audit_obs:
        static_mean_by_m.setdefault(o.canonical_id, []).append(o.score)
    static_avg = {m: float(np.mean(v)) for m, v in static_mean_by_m.items()}

    compute_pairs = [
        (math.log10(registry[m].params_active), t1_theta_map[m])
        for m in t1_theta_map
        if m in registry and registry[m].params_active and registry[m].params_active > 0
    ]
    slope_p, intercept_p = (0.35, -3.5)
    if len(compute_pairs) >= 10:
        xs = np.array([p[0] for p in compute_pairs])
        ys = np.array([p[1] for p in compute_pairs])
        slope_p, intercept_p = np.polyfit(xs, ys, 1)

    benchmaxx_penalty: Dict[str, float] = {}
    integrity_status: Dict[str, str] = {}
    static_vs_t1_gap: Dict[str, float] = {}

    for m in all_candidates:
        t2_z = model_t2_residuals.get(m, [])
        t3_z = model_t3_residuals.get(m, [])
        pos_t2 = [max(0.0, z - 1.5) for z in t2_z]
        pos_t3 = [max(0.0, z - 1.5) for z in t3_z]

        pen = 0.0
        if pos_t2:
            pen += 0.40 * float(np.mean(pos_t2))
        if pos_t3:
            pen += 0.60 * float(np.mean(pos_t3))

        if m in arena_scores and m in static_avg and m in t1_theta_map:
            arena_z = (arena_scores[m]["rating"] - 1250.0) / 173.7178
            if static_avg[m] > 0.80 and arena_z < 0.0 and t1_theta_map[m] < 0.0:
                pen += 0.35

        meta = registry.get(m)
        if meta and meta.params_active and meta.params_active > 0 and m in t1_theta_map:
            expected_t1 = slope_p * math.log10(meta.params_active) + intercept_p
            if (t1_theta_map[m] - expected_t1) > 1.8 and t1_post[m][1] > 0.45:
                pen += 0.15

        benchmaxx_penalty[m] = round(pen, 4)
        all_z = t2_z + t3_z
        static_vs_t1_gap[m] = round(float(np.mean(all_z)), 3) if all_z else 0.0

        if pen >= 0.40:
            integrity_status[m] = "flagged"
        elif m not in t1_theta_map:
            integrity_status[m] = "provisional"
        else:
            integrity_status[m] = "clean"

    log.info("Stage 3: Estimating 4 hierarchical capability axes...")
    combined_obs = tier1_obs + capped_t2_obs
    combined_w = np.concatenate([w_t1, np.array(capped_t2_weights, dtype=np.float64)])

    t1_count_by_model: Dict[str, int] = {}
    t1_axes_by_model: Dict[str, Set[str]] = {}
    for o in tier1_obs:
        t1_count_by_model[o.canonical_id] = t1_count_by_model.get(o.canonical_id, 0) + 1
        t1_axes_by_model.setdefault(o.canonical_id, set()).add(o.axis)

    axis_posts: Dict[str, Dict[str, Tuple[float, float]]] = {}
    axis_lcb_stats: Dict[str, Tuple[float, float]] = {}

    t1_anchor_vals = list(t1_theta_map.values())
    t1_mu = float(np.mean(t1_anchor_vals)) if t1_anchor_vals else 0.0
    t1_sd = max(0.35, float(np.std(t1_anchor_vals))) if t1_anchor_vals else 1.0
    hier_prior_map = {m: 0.65 * th for m, th in t1_theta_map.items()}

    for axis in AXIS_WEIGHTS:
        ax_idx = [i for i, o in enumerate(combined_obs) if o.axis == axis]
        ax_obs = [combined_obs[i] for i in ax_idx]
        ax_w = combined_w[ax_idx]
        post, _ = fit_2pl_irt(ax_obs, ax_w, prior_mean_map=hier_prior_map)
        axis_posts[axis] = post

        ver_lcb_vals = [
            mu - LCB_LAMBDA * sd
            for m_id, (mu, sd) in post.items()
            if t1_count_by_model.get(m_id, 0) >= 2
        ]
        if len(ver_lcb_vals) < 5:
            ver_lcb_vals = [mu - LCB_LAMBDA * sd for (mu, sd) in post.values()]
        mu_ax = float(np.mean(ver_lcb_vals)) if ver_lcb_vals else 0.0
        sd_ax = max(0.35, float(np.std(ver_lcb_vals))) if ver_lcb_vals else 1.0
        axis_lcb_stats[axis] = (mu_ax, sd_ax)

    log.info("Stage 4: Building normalized multi-quality ranking table...")
    rows: List[Dict[str, Any]] = []

    for m in all_candidates:
        meta = registry.get(m) or ModelMetadata(canonical_id=m, display_name=m)
        if not meta.organization:
            meta.organization = normalize_org("", m)
        if not meta.region:
            meta.region = normalize_region("", meta.organization)

        t1_n = t1_count_by_model.get(m, 0)
        t1_ax = len(t1_axes_by_model.get(m, set()))
        has_arena = m in arena_scores
        verified = (t1_n >= 2 and t1_ax >= 2) or (has_arena and t1_n >= 2)

        if not verified and m not in obs_t12_models:
            continue

        z_anchor = ((t1_theta_map[m] - t1_mu) / t1_sd) if m in t1_theta_map else -1.5

        ax_z: Dict[str, float] = {}
        for axis in AXIS_WEIGHTS:
            mu_ax, sd_ax = axis_lcb_stats[axis]
            if m in axis_posts[axis]:
                mu_m, sd_m = axis_posts[axis][m]
                raw_lcb = mu_m - LCB_LAMBDA * sd_m
                ax_z[axis] = (raw_lcb - mu_ax) / sd_ax
            else:
                ax_z[axis] = max(-2.6, 0.65 * z_anchor - 0.50)

        score_context = compute_context_score_2026(meta.context_length, meta.max_output_tokens)
        score_capabilities = compute_capabilities_score_2026(meta)

        overall_z = (
            sum(AXIS_WEIGHTS[ax] * ax_z[ax] for ax in AXIS_WEIGHTS)
            + CAPABILITY_MODIFIER_BETA * (0.45 * (score_context / 100.0) + 0.55 * (score_capabilities / 100.0) - 0.5)
            - BENCHMAXX_PENALTY_GAMMA * benchmaxx_penalty.get(m, 0.0)
        )

        pen = benchmaxx_penalty.get(m, 0.0)
        z_gap = static_vs_t1_gap.get(m, 0.0)
        base_trust = 20.0 + 40.0 * min(1.0, t1_n / 12.0) + 40.0 * (t1_ax / 4.0)
        if not verified:
            base_trust = min(40.0, base_trust * 0.6)
        trust_penalty = min(65.0, pen * 60.0 + max(0.0, z_gap - 0.75) * 12.0)
        score_trust = round(float(np.clip(base_trust - trust_penalty, 0.0, 100.0)), 2)

        blended_price = None
        if meta.input_price_per_m is not None and meta.output_price_per_m is not None:
            blended_price = 0.75 * meta.input_price_per_m + 0.25 * meta.output_price_per_m

        primary_provider = pick_primary_provider(meta.providers, meta.openrouter_id, meta.open_weights)
        status_str = "provisional" if not verified else integrity_status.get(m, "clean")

        rows.append({
            "id": m,
            "name": clean_display_name(meta.display_name),
            "organization": meta.organization or "",
            "region": meta.region,
            "provider": primary_provider,
            "open_weights": meta.open_weights,
            "verified": verified,
            "status": status_str,
            "release_date": meta.release_date.strftime("%Y-%m-%d") if meta.release_date else "",
            "_overall_z": overall_z,
            "score_overall": 0.0,
            "score_coding": z_to_score_100(ax_z["coding"]),
            "score_reasoning": z_to_score_100(ax_z["reasoning"]),
            "score_agentic": z_to_score_100(ax_z["agentic"]),
            "score_alignment": z_to_score_100(ax_z["alignment"]),
            "score_context": score_context,
            "score_capabilities": score_capabilities,
            "score_value": None,
            "score_trust": score_trust,
            "context_tokens": meta.context_length,
            "max_output_tokens": meta.max_output_tokens,
            "thinking": meta.reasoning_mode,
            "vision": meta.vision_in,
            "audio": meta.audio_in,
            "video": meta.video_in,
            "tools": meta.tool_calling,
            "structured_output": meta.structured_output,
            "params_total_b": round(meta.params_total / 1e9, 2) if meta.params_total else None,
            "params_active_b": round(meta.params_active / 1e9, 2) if meta.params_active else None,
            "price_input_1m": round(meta.input_price_per_m, 4) if meta.input_price_per_m is not None else None,
            "price_output_1m": round(meta.output_price_per_m, 4) if meta.output_price_per_m is not None else None,
            "price_blended_1m": round(blended_price, 4) if blended_price is not None else None,
            "arena_elo": round(arena_scores[m]["rating"], 1) if m in arena_scores else None,
            "tier1_evals": t1_n,
            "axes_covered": t1_ax,
            "benchmaxx_z_gap": z_gap,
            "openrouter_id": meta.openrouter_id or "",
            "hf_id": meta.hf_id or "",
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    ver_mask = df["verified"].values
    ov = df["_overall_z"].astype(float).values
    ov_mu = float(np.mean(ov[ver_mask])) if ver_mask.any() else float(np.mean(ov))
    ov_sd = max(0.35, float(np.std(ov[ver_mask]))) if ver_mask.any() else max(0.35, float(np.std(ov)))
    df["score_overall"] = [z_to_score_100((v - ov_mu) / ov_sd, scale=2.2) for v in ov]

    df = df.sort_values(
        by=["verified", "_overall_z", "tier1_evals"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))

    priced_mask = df["verified"] & df["price_blended_1m"].notna() & (df["price_blended_1m"] > 0)
    if priced_mask.sum() >= 5:
        log_p = np.log10(df.loc[priced_mask, "price_blended_1m"].astype(float).values)
        g_sc = df.loc[priced_mask, "score_overall"].astype(float).values
        slope_v, intercept_v = np.polyfit(log_p, g_sc, 1)
        surplus = g_sc - (slope_v * log_p + intercept_v)
        df.loc[priced_mask, "score_value"] = [z_to_score_100(s / 12.0, scale=2.0) for s in surplus]

    df = df.drop(columns=["_overall_z"])
    return df


# ---------------------------------------------------------------------------
# Language-Agnostic CSV & JSON Metadata Serialization
# ---------------------------------------------------------------------------
BOOL_COLS = ("open_weights", "verified", "thinking", "vision", "audio", "video", "tools", "structured_output")
INT_COLS = ("rank", "context_tokens", "max_output_tokens", "tier1_evals", "axes_covered")
SCORE_COLS = (
    "score_overall", "score_coding", "score_reasoning", "score_agentic",
    "score_alignment", "score_context", "score_capabilities", "score_value", "score_trust",
)
PRICE_COLS = ("price_input_1m", "price_output_1m", "price_blended_1m")
PARAM_COLS = ("params_total_b", "params_active_b")


def _fmt_clean_num(val: Any, decimals: int) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = f"{float(val):.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def format_language_agnostic_csv(df: pd.DataFrame, filepath: str) -> None:
    out = df.copy()
    for c in BOOL_COLS:
        if c in out.columns:
            out[c] = out[c].map(lambda x: "true" if bool(x) else "false")
    for c in INT_COLS:
        if c in out.columns:
            out[c] = out[c].map(
                lambda x: "" if (x is None or (isinstance(x, float) and math.isnan(x))) else str(int(round(float(x))))
            )
    for c in SCORE_COLS:
        if c in out.columns:
            out[c] = out[c].map(lambda x: "" if (x is None or (isinstance(x, float) and math.isnan(x))) else f"{float(x):.2f}")
    for c in PRICE_COLS:
        if c in out.columns:
            out[c] = out[c].map(lambda x: _fmt_clean_num(x, 4))
    for c in PARAM_COLS:
        if c in out.columns:
            out[c] = out[c].map(lambda x: _fmt_clean_num(x, 2))
    if "arena_elo" in out.columns:
        out["arena_elo"] = out["arena_elo"].map(lambda x: _fmt_clean_num(x, 1))
    if "benchmaxx_z_gap" in out.columns:
        out["benchmaxx_z_gap"] = out["benchmaxx_z_gap"].map(lambda x: _fmt_clean_num(x, 3))

    out = out.fillna("")
    out.to_csv(
        filepath,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )


def write_meta_json(df: pd.DataFrame, out_dir: str) -> None:
    schema = {
        "generated_at_utc": dt.datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_models": int(len(df)),
        "verified_models": int(df["verified"].sum()) if not df.empty else 0,
        "flagged_models": int((df["status"] == "flagged").sum()) if not df.empty else 0,
        "provisional_models": int((df["status"] == "provisional").sum()) if not df.empty else 0,
        "csv_conventions": {
            "encoding": "utf-8",
            "line_ending": "LF",
            "booleans": ["true", "false"],
            "null_representation": "",
        },
        "columns": {
            "rank": {"type": "integer", "desc": "Global rank (1 = best)"},
            "id": {"type": "string", "desc": "Canonical version-preserving slug"},
            "name": {"type": "string", "desc": "Display name"},
            "organization": {"type": "string", "desc": "Model creator organization"},
            "region": {"type": "string", "desc": "ISO 3166-1 alpha-2 country/region code"},
            "provider": {"type": "string", "desc": "Primary API router, direct host, or weight availability"},
            "open_weights": {"type": "boolean", "desc": "Whether model weights are publicly downloadable"},
            "verified": {"type": "boolean", "desc": "Passed minimum Tier-1 cross-axis verification quorum"},
            "status": {"type": "string", "enum": ["clean", "flagged", "provisional"]},
            "release_date": {"type": "date", "format": "YYYY-MM-DD"},
            "score_overall": {"type": "number", "range": [0, 100]},
            "score_coding": {"type": "number", "range": [0, 100]},
            "score_reasoning": {"type": "number", "range": [0, 100]},
            "score_agentic": {"type": "number", "range": [0, 100]},
            "score_alignment": {"type": "number", "range": [0, 100]},
            "score_context": {"type": "number", "range": [0, 100], "desc": "2026-calibrated context + output decode score (256k~50, 1M~85)"},
            "score_capabilities": {"type": "number", "range": [0, 100], "desc": "Tools, structured JSON, thinking, omni-modal & long-decode readiness"},
            "score_value": {"type": "number", "range": [0, 100], "desc": "Cost-efficiency surplus vs market curve"},
            "score_trust": {"type": "number", "range": [0, 100], "desc": "Tier-1 coverage minus benchmaxxing divergence penalty"},
            "context_tokens": {"type": "integer", "unit": "tokens"},
            "max_output_tokens": {"type": "integer", "unit": "tokens"},
            "thinking": {"type": "boolean", "desc": "Supports controllable/adaptive reasoning"},
            "vision": {"type": "boolean", "desc": "Supports image/document input"},
            "audio": {"type": "boolean", "desc": "Supports native audio input"},
            "video": {"type": "boolean", "desc": "Supports native video input"},
            "tools": {"type": "boolean", "desc": "Supports function/tool calling"},
            "structured_output": {"type": "boolean", "desc": "Supports JSON schema / structured outputs"},
            "params_total_b": {"type": "number", "unit": "billions"},
            "params_active_b": {"type": "number", "unit": "billions"},
            "price_input_1m": {"type": "number", "unit": "USD per 1M input tokens"},
            "price_output_1m": {"type": "number", "unit": "USD per 1M output tokens"},
            "price_blended_1m": {"type": "number", "unit": "USD per 1M tokens (75/25 input/output)"},
            "arena_elo": {"type": "number", "desc": "LMArena style-controlled overall Bradley-Terry rating"},
            "tier1_evals": {"type": "integer", "desc": "Count of independent contamination-controlled evaluations"},
            "axes_covered": {"type": "integer", "range": [0, 4]},
            "benchmaxx_z_gap": {"type": "number", "desc": "Mean residual z-score of static/self-reported vs Tier-1 scores"},
            "openrouter_id": {"type": "string"},
            "hf_id": {"type": "string"},
        },
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(schema, fh, indent=2)
        fh.write("\n")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate VeritasRank global LLM ranking CSVs.")
    parser.add_argument(
        "--out-dir",
        default="data",
        help="Output directory for models.csv, models_verified.csv, and meta.json (default: data)",
    )
    parser.add_argument(
        "--skip-hf-audit",
        action="store_true",
        help="Skip sampling Hugging Face official leaderboards for Tier-3 claim auditing.",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    registry: Dict[str, ModelMetadata] = {}
    observations: List[Observation] = []
    arena_scores: Dict[str, Dict[str, float]] = {}

    ingest_openrouter(registry)
    ingest_models_dev(registry)
    ingest_epoch_models(registry)

    ingest_epoch_benchmarks(registry, observations)
    ingest_lmarena(registry, observations, arena_scores)
    ingest_livebench(registry, observations)
    ingest_aider_polyglot(registry, observations)
    ingest_swebench_official(registry, observations)
    if not args.skip_hf_audit:
        ingest_hf_unverified_claims(registry, observations)

    log.info(
        "Ingestion complete: %d catalog models, %d raw benchmark observations.",
        len(registry),
        len(observations),
    )

    ranked_df = build_rankings(registry, observations, arena_scores)
    models_csv = os.path.join(args.out_dir, "models.csv")
    verified_csv = os.path.join(args.out_dir, "models_verified.csv")

    format_language_agnostic_csv(ranked_df, models_csv)
    verified_df = ranked_df[ranked_df["verified"]].copy()
    format_language_agnostic_csv(verified_df, verified_csv)
    write_meta_json(ranked_df, args.out_dir)

    n_verified = int(ranked_df["verified"].sum()) if not ranked_df.empty else 0
    n_flagged = int((ranked_df["status"] == "flagged").sum()) if not ranked_df.empty else 0
    log.info(
        "Saved %d models (%d verified, %d flagged) to %s",
        len(ranked_df),
        n_verified,
        n_flagged,
        args.out_dir,
    )

    preview_cols = [
        "rank", "name", "organization", "region", "status",
        "score_overall", "score_coding", "score_reasoning",
        "score_agentic", "score_alignment", "score_value",
    ]
    print("\nTop 15 Ranked LLMs:")
    print(ranked_df[preview_cols].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
