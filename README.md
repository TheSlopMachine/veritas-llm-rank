# VeritasRank — Contamination-Resilient Global LLM Rankings

Automatically updated daily CSV & JSON rankings of open-weight and proprietary Large Language Models, engineered to be **resilient against benchmaxxing** (static benchmark memorization, self-reported inflation, and selective reporting) without requiring API keys to run private evaluations.

## Generated Artifacts

* [`data/models.csv`](data/models.csv) — Complete ranked table (verified models ordered first, followed by provisional/single-axis models).
* [`data/models_verified.csv`](data/models_verified.csv) — Strict `verified == true` slice ready for production model routers and apps.
* [`data/meta.json`](data/meta.json) — Generation timestamp, model counts, and machine-readable column contract.

All CSV files use UTF-8 (no BOM), Unix LF (`\n`), lowercase `true`/`false` booleans, clean integer formatting (no `.0`), and empty strings for missing values.

## Methodology Overview

1. **Zero-Auth Federated Ingestion:**
   * **Catalog & Capabilities:** OpenRouter Models API, Models.dev, Epoch AI Models Database.
   * **Tier-1 Contamination-Controlled Anchors:** Epoch AI *Inspect* runs, LMArena Style-Controlled Bradley-Terry dataset, LiveBench 2.0, Aider Polyglot.
   * **Tier-2 / Tier-3 Audits:** Epoch external runs, SWE-bench Verified (distinguishing maintainer-checked vs. unchecked claims), and Hugging Face `benchmark:official` leaderboards (`verified` vs. self-reported YAML PRs).
2. **Hierarchical 2PL Bayesian IRT + Anti-Benchmaxxing Auditor:**
   * Fits a Tier-1 latent capability anchor first.
   * Scores static Tier-2 and self-reported Tier-3 claims against Tier-1 expectations, applying exponential temporal exposure decay, asymmetric Huber capping, and divergence penalties (`flagged` status + `score_trust` deduction).
   * Fits four domain axes (`coding`, `reasoning`, `agentic`, `alignment`) using an empirical Bayes hierarchical prior so sparse evaluations do not collapse unfairly, while still applying a conservative omission discount.
3. **2026-Calibrated Capability & Context Scales:**
   * `score_context` treats `256k` as mid-tier (`50`), `128k` as legacy/cramped (`~26`), `1M` + high output headroom as modern standard (`~84–89`), and `2M` as ultra-long (`~95`).
   * `score_capabilities` differentiates basic table stakes (`tools`, `structured_output`) from adaptive `thinking`, native `vision` + `audio` + `video`, and `>=64k` long-decode support.

## Multi-Quality Sorting Recipes

Every `score_*` column is smoothly normalized onto `[0.0, 100.0]` with zero flat top-end clipping (`higher` is always better). Always filter `verified == true` before combining domain scores.

### SQL / DuckDB Examples

**Autonomous Coding Agent (Code + Agentic + Context):**
```sql
SELECT rank, name, organization, price_blended_1m,
       ROUND(0.45 * score_coding + 0.30 * score_agentic + 0.15 * score_context + 0.10 * score_trust, 2) AS fit_score
FROM 'data/models_verified.csv'
WHERE tools = true AND context_tokens >= 128000
ORDER BY fit_score DESC
LIMIT 15;
```

**Deep Research Model (Reasoning + Long Context + Trust):**
```sql
SELECT rank, name, organization, context_tokens,
       ROUND(0.55 * score_reasoning + 0.25 * score_context + 0.10 * score_alignment + 0.10 * score_trust, 2) AS research_score
FROM 'data/models_verified.csv'
WHERE context_tokens >= 200000
ORDER BY research_score DESC
LIMIT 15;
```

**Best Value Workhorse (Geometric Mean prevents cheap weak models from dominating):**
```sql
SELECT rank, name, price_blended_1m, score_overall, score_value,
       ROUND(POWER(score_overall, 0.55) * POWER(score_value, 0.35) * POWER(score_trust, 0.10), 2) AS value_fit
FROM 'data/models_verified.csv'
WHERE price_blended_1m <= 1.0 AND score_value IS NOT NULL
ORDER BY value_fit DESC
LIMIT 15;
```

## Run Locally

```bash
pip install -r requirements.txt
python scripts/veritas_rank.py --out-dir data
```

## Data Attributions

Generated datasets combine public data from **Epoch AI** (CC BY 4.0) [2.4.2, 2.4.3], **LMArena** (CC BY 4.0) [5.1.1], **LiveBench** (CC BY-SA 4.0) [4.3.7], **Aider** (Apache 2.0), **SWE-bench**, **OpenRouter**, **Models.dev**, and **Hugging Face**.
