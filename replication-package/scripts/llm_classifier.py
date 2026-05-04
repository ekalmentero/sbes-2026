"""
LLM Classifier — Step 2 of the Combined Pipeline
=================================================
Reads candidate_issues.csv produced by github_issue_miner.py,
sends each issue to the Anthropic Claude API for classification,
and outputs a classified dataset ready for analysis.

SETUP:
    pip install anthropic pandas tqdm python-dotenv

USAGE:
    python llm_classifier.py
    python llm_classifier.py --input output/candidate_issues.csv
    python llm_classifier.py --validate-only  # Only run on manual review sample
"""

import os
import json
import time
import argparse
import logging
import pandas as pd
import anthropic
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
INPUT_FILE        = "output/candidate_issues.csv"
OUTPUT_FILE       = "output/classified_issues.csv"
REVIEW_FILE       = "output/needs_manual_review.csv"
LOG_FILE          = "output/llm_classifier.log"

MODEL             = "claude-haiku-4-5-20251001"   # Fast and cheap for classification
MAX_TOKENS        = 300
BATCH_SIZE        = 10    # Issues per batch before saving checkpoint
SLEEP_BETWEEN     = 0.3   # Seconds between API calls to avoid rate limits

# Confidence threshold below which issues go to manual review queue
MANUAL_REVIEW_THRESHOLD = "medium"  # "low" = only low confidence; "medium" = low + medium

# ─────────────────────────────────────────────
# TAXONOMY — must match github_issue_miner.py
# ─────────────────────────────────────────────

# ── TAXONOMY (paper names, grouped by Freed et al. 2025 Green SE principles) ──
#
# Energy Efficiency principle:
#   memory_consumption, cpu_consumption, energy_power_usage, computational_overhead
# Sustainable Design principle:
#   responsiveness_degradation, io_network_overhead, general_resource_waste
# Life Cycle Assessment principle:
#   performance_regression, latency_response_time, profiling_benchmarking
# Not relevant:
#   not_relevant

CATEGORIES = [
    # Energy Efficiency (Freed et al., 2025)
    "memory_consumption",
    "cpu_consumption",
    "energy_power_usage",
    "computational_overhead",
    # Sustainable Design (Freed et al., 2025)
    "responsiveness_degradation",
    "io_network_overhead",
    "general_resource_waste",
    # Life Cycle Assessment (Freed et al., 2025)
    "performance_regression",
    "latency_response_time",
    "profiling_benchmarking",
    # False positive
    "not_relevant",
]

CATEGORY_DESCRIPTIONS = {
    # -- Energy Efficiency --
    "memory_consumption":        "Issue is about excessive memory use, memory leaks, heap growth, OOM errors, or RAM consumption (Energy Efficiency principle)",
    "cpu_consumption":           "Issue is about high CPU usage, processing overhead, busy-waiting, spin loops, or CPU spikes (Energy Efficiency principle)",
    "energy_power_usage":        "Issue is explicitly about energy consumption, battery drain, power draw, wattage, or carbon footprint (Energy Efficiency principle)",
    "computational_overhead":    "Issue is about unnecessary computational overhead, bottlenecks, lock contention, or hot paths that increase resource use (Energy Efficiency principle)",
    # -- Sustainable Design --
    "responsiveness_degradation":"Issue describes unresponsive, slow, lagging, or freezing behavior that wastes CPU cycles or degrades user experience (Sustainable Design principle)",
    "io_network_overhead":       "Issue is about excessive disk I/O, redundant network calls, bandwidth waste, N+1 queries, or storage overhead (Sustainable Design principle)",
    "general_resource_waste":    "Issue is about general resource waste or efficiency improvement not covered by the above categories (Sustainable Design principle)",
    # -- Life Cycle Assessment --
    "performance_regression":    "Issue describes a measurable slowdown, throughput drop, or degradation compared to a previous version (Life Cycle Assessment principle)",
    "latency_response_time":     "Issue is about high latency, response time increases, tail latency, or p99 degradation (Life Cycle Assessment principle)",
    "profiling_benchmarking":    "Issue involves profiling, benchmarking, flame graphs, or performance measurement tools to assess resource consumption (Life Cycle Assessment principle)",
    # -- Not relevant --
    "not_relevant":              "The issue matched a keyword but is NOT actually about energy, performance, or resource efficiency",
}

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────

os.makedirs("output", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# PROMPT BUILDER
# ─────────────────────────────────────────────

def build_prompt(title: str, body: str, matched_keywords: str) -> str:
    """
    Construct the classification prompt for a single issue.
    The prompt asks for structured JSON output to make parsing reliable.
    """
    category_list = "\n".join(
        f'  - "{cat}": {desc}' for cat, desc in CATEGORY_DESCRIPTIONS.items()
    )

    body_excerpt = (body or "")[:1500]  # Limit body to control token usage

    return f"""You are a research assistant helping classify GitHub issues for a software sustainability study.

## Task
Classify the following GitHub issue into exactly ONE of the provided categories.
The issue was pre-selected because it matched sustainability-related keywords: [{matched_keywords}]
Your job is to confirm whether it is truly relevant and assign the most specific category.

## Categories
{category_list}

## GitHub Issue
**Title:** {title}

**Body:**
{body_excerpt}

## Instructions
Respond ONLY with a valid JSON object — no preamble, no markdown, no explanation outside the JSON.
Use this exact structure:

{{
  "category": "<one of the category keys above>",
  "confidence": "<high | medium | low>",
  "justification": "<one sentence explaining your classification>",
  "is_relevant": <true | false>
}}

Rules:
- "is_relevant" is false only when category is "not_relevant"
- "confidence" reflects how certain you are given the available text
- If the body is empty or too short to judge, set confidence to "low"
- Pick the MOST SPECIFIC category that applies; use "general_resource_waste" only as a last resort
"""


# ─────────────────────────────────────────────
# API CALL
# ─────────────────────────────────────────────

def classify_with_llm(client, title, body, matched_keywords, retries=3):
    """Send one issue to the LLM and return parsed classification."""
    prompt = build_prompt(title, body, matched_keywords)

    for attempt in range(retries):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}],
            )
            raw_text = response.content[0].text.strip()

            # Strip markdown code fences if present (e.g. ```json ... ```)
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[-1]  # remove first line
                raw_text = raw_text.rsplit("```", 1)[0]  # remove closing fence
                raw_text = raw_text.strip()

            # Parse JSON response
            result = json.loads(raw_text)

            # Validate expected keys
            assert "category"      in result
            assert "confidence"    in result
            assert "justification" in result
            assert "is_relevant"   in result
            assert result["category"] in CATEGORIES

            return result

        except (json.JSONDecodeError, AssertionError, KeyError) as e:
            log.warning(f"Parse error on attempt {attempt+1}: {e} | Raw: {raw_text[:200]}")
            time.sleep(2)

        except anthropic.RateLimitError:
            wait = 30 * (attempt + 1)
            log.warning(f"Rate limited. Waiting {wait}s ...")
            time.sleep(wait)

        except Exception as e:
            log.error(f"API error on attempt {attempt+1}: {e}")
            time.sleep(5)

    # All retries failed — return a fallback
    return {
        "category":      "error",
        "confidence":    "low",
        "justification": "Classification failed after all retries.",
        "is_relevant":   False,
    }


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def main(input_file, validate_only=False):
    if not ANTHROPIC_API_KEY:
        log.error("ANTHROPIC_API_KEY not set. Add it to .env or environment.")
        return

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    log.info(f"Loading candidates from: {input_file}")
    df = pd.read_csv(input_file)
    log.info(f"Total candidates to classify: {len(df)}")

    # Resume support: skip already classified rows
    if os.path.exists(OUTPUT_FILE):
        done_df = pd.read_csv(OUTPUT_FILE)
        done_ids = set(zip(done_df["repo"], done_df["issue_number"]))
        before = len(df)
        df = df[~df.apply(lambda r: (r["repo"], r["issue_number"]) in done_ids, axis=1)]
        log.info(f"Resuming: skipping {before - len(df)} already classified issues")

    # Optional: only classify a validation sample
    if validate_only:
        df = df.sample(n=min(150, len(df)), random_state=42)
        log.info(f"Validation mode: classifying {len(df)} issues")

    results      = []
    review_queue = []

    for i, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc="Classifying")):
        title    = str(row.get("title", ""))
        body     = str(row.get("body", ""))
        keywords = str(row.get("matched_keywords", ""))

        classification = classify_with_llm(client, title, body, keywords)

        # Merge original row with LLM output
        enriched = row.to_dict()
        enriched["llm_category"]      = classification["category"]
        enriched["llm_confidence"]    = classification["confidence"]
        enriched["llm_justification"] = classification["justification"]
        enriched["llm_is_relevant"]   = classification["is_relevant"]
        enriched["llm_error"]         = classification["category"] == "error"

        results.append(enriched)

        # Flag for manual review if low/medium confidence
        needs_review = (
            classification["confidence"] == "low" or
            (MANUAL_REVIEW_THRESHOLD == "medium" and classification["confidence"] == "medium") or
            classification["category"] == "error"
        )
        if needs_review:
            review_row = {
                "repo":            enriched.get("repo"),
                "issue_number":    enriched.get("issue_number"),
                "issue_url":       enriched.get("issue_url"),
                "title":           title,
                "body":            body[:500],
                "matched_keywords":keywords,
                "llm_category":    classification["category"],
                "llm_confidence":  classification["confidence"],
                "llm_justification": classification["justification"],
                "your_category":   "",   # Column for you to fill in
                "your_notes":      "",
            }
            review_queue.append(review_row)

        # Rate limiting
        time.sleep(SLEEP_BETWEEN)

        # Checkpoint save every BATCH_SIZE issues
        if (i + 1) % BATCH_SIZE == 0:
            _save_results(results, review_queue, append=(i >= BATCH_SIZE))
            results      = []
            review_queue = []

    # Final save
    _save_results(results, review_queue, append=True)

    # Summary stats
    all_classified = pd.read_csv(OUTPUT_FILE)
    log.info("\n── Classification Summary ───────────────────")
    log.info(f"Total classified      : {len(all_classified)}")
    log.info(f"Relevant issues       : {all_classified['llm_is_relevant'].sum()}")
    log.info(f"Not relevant          : {(~all_classified['llm_is_relevant'].astype(bool)).sum()}")
    log.info(f"Errors                : {all_classified['llm_error'].sum()}")
    log.info("\nCategory distribution:")
    log.info(all_classified["llm_category"].value_counts().to_string())
    log.info("\nConfidence distribution:")
    log.info(all_classified["llm_confidence"].value_counts().to_string())
    log.info(f"\nManual review queue   : {os.path.exists(REVIEW_FILE) and len(pd.read_csv(REVIEW_FILE))} issues")
    log.info(f"\nOutput: {OUTPUT_FILE}")
    log.info("Next step: run analysis.py on classified_issues.csv")


def _save_results(results, review_queue, append=False):
    """Save classified results to CSV, with append support for checkpointing."""
    if results:
        mode   = "a" if append and os.path.exists(OUTPUT_FILE) else "w"
        header = not (append and os.path.exists(OUTPUT_FILE))
        pd.DataFrame(results).to_csv(OUTPUT_FILE, mode=mode, header=header, index=False)

    if review_queue:
        mode   = "a" if append and os.path.exists(REVIEW_FILE) else "w"
        header = not (append and os.path.exists(REVIEW_FILE))
        pd.DataFrame(review_queue).to_csv(REVIEW_FILE, mode=mode, header=header, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-based issue classifier")
    parser.add_argument("--input",         default=INPUT_FILE, help="Path to candidate_issues.csv")
    parser.add_argument("--validate-only", action="store_true", help="Classify only a small validation sample")
    args = parser.parse_args()
    main(args.input, args.validate_only)
