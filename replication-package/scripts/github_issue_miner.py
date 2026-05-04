"""
GitHub Issue Miner — Option 3: Keyword Rule-Based Classification
================================================================
Research: How do OSS developers discuss and resolve energy/performance issues?

SETUP:
    pip install requests pandas tqdm python-dotenv

USAGE:
    1. Set your GitHub token in a .env file: GITHUB_TOKEN=ghp_xxx
    2. Edit REPOS list below or pass a file with repos (owner/name per line)
    3. Run: python github_issue_miner.py

OUTPUT:
    - all_issues.csv          → full issue corpus collected
    - candidate_issues.csv    → issues matched by keyword rules
    - keyword_stats.csv       → how many issues each keyword matched
    - false_negative_sample.csv → random sample of rejected issues for manual validation
"""

import os
import re
import csv
import time
import random
import logging
import requests
import pandas as pd
from tqdm import tqdm
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------
# CONFIGURATION — edit these before running
# ---------------------------------------------

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")  # Required — set in .env file

# Repositories to mine (owner/repo format)
# Stratified sample: 50 repos across 5 language/domain strata
REPOS = [
    "systemd/systemd",
    "yugabyte/yugabyte-db",
    "redis/redis",
    "openssl/openssl",
    "rust-lang/rust",
    "curl/curl",
    "libuv/libuv",
    "duckdb/duckdb",
    "caddyserver/caddy",
    "ImageMagick/ImageMagick",
    "spring-projects/spring-framework",
    "golang/go",
    "grpc/grpc-java",
    "netty/netty",
    "eclipse-vertx/vert.x",
    "etcd-io/etcd",
    "micronaut-projects/micronaut-core",
    "traefik/traefik",
    "quarkusio/quarkus",
    "prestodb/presto",
    "pytorch/pytorch",
    "scikit-learn/scikit-learn",
    "dask/dask",
    "ray-project/ray",
    "huggingface/transformers",
    "dmlc/xgboost",
    "lightgbm-org/LightGBM",
    "pandas-dev/pandas",
    "keras-team/keras",
    "apache/beam",
    "nodejs/node",
    "facebook/react",
    "vuejs/vue",
    "webpack/webpack",
    "vercel/next.js",
    "denoland/deno",
    "vitejs/vite",
    "angular/angular",
    "microsoft/vscode",
    "sveltejs/svelte",
    "flutter/flutter",
    "facebook/react-native",
    "square/okhttp",
    "square/retrofit",
    "coil-kt/coil",
    "bumptech/glide",
    "google/ExoPlayer",
    "realm/realm-java",
    "Alamofire/Alamofire",
    "javalin/javalin"
]

# Issue collection settings
MAX_ISSUES_PER_REPO = 2000       # Cap per repo to avoid rate limit exhaustion
ISSUE_STATE        = "closed"    # "closed" | "open" | "all"
MIN_COMMENTS       = 0           # Filter out issues with no engagement if desired
FALSE_NEG_SAMPLE_N = 200         # Size of random sample from rejected issues for validation

OUTPUT_DIR = "output"

# -----------------------------------------------------------------
# STEP 1 — KEYWORD TAXONOMY (Broad, synonym-aware, high recall)
#
# Structure: each category maps a CONCEPT to all its known VARIANTS.
# An issue matches a category if ANY pattern matches title OR body.
# Patterns use word boundaries (\b) to avoid false substring matches.
# -----------------------------------------------------------------

KEYWORD_RULES = {

    # -- CONCEPT: Slow / Unresponsive ----------------------------
    # Variants: slow, laggy, sluggish, hangs, freezes, stalls, unresponsive
    "slow_unresponsive": [
        r"\bslow(er|ness|down)?\b",
        r"\blagg(y|ing)\b",
        r"\bsluggi(sh|shness)\b",
        r"\bhang(s|ing|ed)?\b",
        r"\bfreez(es|ing|ed)\b",
        r"\bstall(s|ing|ed)?\b",
        r"\bunresponsive\b",
        r"\bnot responding\b",
        r"\bblocking (the|main|UI) thread\b",
    ],

    # -- CONCEPT: Memory Efficiency ------------------------------
    # Variants: memory leak, leak, leaking, heap, OOM, out of memory,
    #           RSS, retained, heap growth, memory bloat
    "memory_efficiency": [
        r"\bmemory leak\b",
        r"\bleakin(g|s)\b",
        r"\bheap (overflow|size|usage|dump|growth|pressure)\b",
        r"\bout[- ]of[- ]memory\b",
        r"\bOOM\b",
        r"\bmemory (consumption|footprint|pressure|spike|usage|bloat)\b",
        r"\bhigh (RAM|memory)\b",
        r"\bmemory (not freed|not released|grows)\b",
        r"\bgarbage collect\w*\b",
        r"\bRAM usage\b",
        r"\bRSS (growth|increase|high)\b",
        r"\bretained (objects?|memory|heap)\b",
        r"\bmemory (retained|unreleased|allocated)\b",
    ],

    # -- CONCEPT: CPU Efficiency ---------------------------------
    # Variants: high CPU, cpu spike, 100% cpu, busy loop, spin,
    #           pegged, maxed out, cpu bound, thread starvation
    "cpu_efficiency": [
        r"\bCPU (usage|spike|load|utilization|overhead|consumption|bound)\b",
        r"\bhigh CPU\b",
        r"\bCPU[- ]intensive\b",
        r"\bprocessor (load|usage|overhead)\b",
        r"\b100%\s*CPU\b",
        r"\bbusy[- ]wait\w*\b",
        r"\bspin(ning)?[- ](loop|lock|wait)\b",
        r"\bthread starvation\b",
        r"\bexcessive (computation|processing|CPU)\b",
        r"\bCPU (pegged|maxed|saturated)\b",
        r"\bhot (loop|path|function)\b",
        r"\bpinned (core|thread|CPU)\b",
    ],

    # -- CONCEPT: Energy / Power / Battery -----------------------
    # Variants: energy, power consumption, battery drain, watt,
    #           joule, carbon, green software, low-power, eco
    "energy_power": [
        r"\benergy (consumption|efficiency|usage|footprint|aware)\b",
        r"\bpower (consumption|draw|usage|drain)\b",
        r"\bbattery (drain|life|usage|consumption|impact)\b",
        r"\bwatt(s|age)?\b",
        r"\bjoule\b",
        r"\bcarbon (footprint|emission|aware)\b",
        r"\bgreen (software|computing|code|IT)\b",
        r"\beco[- ]friendly\b",
        r"\benergy[- ]efficient\b",
        r"\blow[- ]power (mode|state|device)\b",
        r"\bpower[- ]hungry\b",
        r"\bsustainab\w+\b",
    ],

    # -- CONCEPT: Performance Regression -------------------------
    # Variants: performance regression, perf, slowdown, degradation,
    #           throughput drop, latency increase, slower than before
    "performance_regression": [
        r"\bperformance (regression|degradation|drop|issue|problem|cliff)\b",
        r"\bperf (regression|drop|issue|degradation)\b",
        r"\bslowdown\b",
        r"\blatency (spike|increase|issue|regression|degradation)\b",
        r"\bresponse time (increase|degraded|worse|higher)\b",
        r"\bthroughput (drop|decrease|degraded|regression)\b",
        r"\bperformance (worse|degraded|dropped|tank\w*)\b",
        r"\bslower than (before|version|previously|expected)\b",
        r"\bregress\w+ in (performance|speed|throughput)\b",
        r"\bspeed regression\b",
        r"\b\d+x? (slower|faster) than\b",
        r"\bperformance (cliff|tank\w*|crater\w*)\b",
    ],

    # -- CONCEPT: Latency -----------------------------------------
    # Variants: latency, delay, response time, round trip, wait time
    "latency": [
        r"\bhigh latency\b",
        r"\blatency (spike|issue|problem|increase)\b",
        r"\bdelay(s|ed|ing)?\b",
        r"\bresponse time\b",
        r"\bround[- ]trip (time|latency)\b",
        r"\bwait time\b",
        r"\bp99\b",
        r"\bpercent(ile)? latency\b",
        r"\btail latency\b",
        r"\btime[- ]to[- ](first[- ]byte|interactive|paint)\b",
    ],

    # -- CONCEPT: I/O and Network Efficiency ---------------------
    # Variants: I/O bottleneck, disk thrashing, redundant requests,
    #           excessive reads/writes, bandwidth waste
    "io_network_efficiency": [
        r"\bI/O (bottleneck|overhead|bound|intensive|wait)\b",
        r"\bdisk (usage|I/O|thrashing|bottleneck)\b",
        r"\bnetwork (overhead|usage|traffic|bandwidth|congestion)\b",
        r"\bunnecessary (requests?|calls?|queries|fetches?)\b",
        r"\bredundant (fetch|call|query|read|write|request)\b",
        r"\bexcessive (I/O|reads?|writes?|network|requests?)\b",
        r"\bbandwidth (usage|consumption|waste|hog)\b",
        r"\btoo many (requests?|calls?|queries|connections?)\b",
        r"\bN\+1 (query|problem|issue)\b",
        r"\bconnection (pool|leak|exhaustion)\b",
    ],

    # -- CONCEPT: Overhead / Bottleneck --------------------------
    # Variants: overhead, bottleneck, hot path, regression
    "overhead_bottleneck": [
        r"\bbottleneck\b",
        r"\boverhead (is|too|very|high|excessive)\b",
        r"\bhigh overhead\b",
        r"\bunnecessary overhead\b",
        r"\bhot (path|spot|function|loop)\b",
        r"\bcontention\b",
        r"\block contention\b",
        r"\bperformance bottleneck\b",
    ],

    # -- CONCEPT: Resource General --------------------------------
    # Variants: resource consumption, resource-intensive, footprint,
    #           optimize resource, efficiency improvement
    "resource_general": [
        r"\bresource (consumption|usage|leak|exhaustion|waste)\b",
        r"\bresource[- ]intensive\b",
        r"\bhigh (resource|overhead)\b",
        r"\boptimize (resource|usage|consumption)\b",
        r"\bunnecessary (overhead|resource|computation|allocation)\b",
        r"\befficiency (improvement|issue|concern|gain)\b",
        r"\boptimization opportunity\b",
        r"\bfootprint (reduction|too large|high)\b",
        r"\bresource (hungry|hog|heavy)\b",
    ],

    # -- CONCEPT: Profiling / Benchmarking -----------------------
    # These indicate developer-level technical signals (high precision)
    "profiling_benchmark": [
        r"\bprofil(e|ing|er)\b",
        r"\bbenchmark(s|ing|ed)?\b",
        r"\bflame ?graph\b",
        r"\bperf (trace|report|stat|record)\b",
        r"\bvalgrind\b",
        r"\bheaptrack\b",
        r"\bpprof\b",
        r"\basync[- ]profiler\b",
        r"\bYourKit\b",
        r"\bJVisualVM\b",
        r"\bInstruments\.app\b",
        r"\bperf report\b",
    ],
}

# -----------------------------------------------------------------
# STEP 2 — NOISE FILTER (domain-safe hard exclusions)
#
# Applied AFTER keyword matching to remove support questions,
# environment-specific complaints, and other non-issue content.
# Deliberately avoids stack-trace requirements to prevent
# mobile/frontend bias.
# -----------------------------------------------------------------

# Patterns that indicate a support question rather than a bug report
NOISE_TITLE_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"^how (to|do|can|should|would)\b",
        r"^what (is|are|should|would)\b",
        r"^is (it|there|this|that) (possible|normal|expected|correct)\b",
        r"^any (tips|suggestions|advice|help|ideas)\b",
        r"^best (way|practice|approach) to\b",
        r"^can (i|we|someone|you)\b",
        r"^does .+ support\b",
        r"^question:",
        r"^\[question\]",
    ]
]

# Labels that mark support/discussion threads — not bug reports
NOISE_LABELS = {
    "question", "help wanted", "discussion", "support",
    "invalid", "wontfix", "won't fix", "duplicate",
    "not a bug", "by design",
}

# Patterns in body that indicate an environment-only complaint
NOISE_BODY_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"works (fine|perfectly|correctly) on my (machine|pc|computer|laptop)",
        r"only (happens|occurs|reproduces) on my (machine|pc|setup)",
        r"my (machine|pc|laptop|computer) is slow",
    ]
]


def is_noise(title: str, body: str, labels_str: str, body_length: int,
             reporter_type: str) -> tuple[bool, str]:
    """
    Returns (True, reason) if the issue should be filtered out as noise,
    (False, "") otherwise.

    Checks (in order of cost):
      1. Reporter is a bot
      2. Body too short to be a real report
      3. Label marks it as support/discussion
      4. Title matches a question pattern
      5. Body matches environment-only complaint
    """
    # 1. Bot reporters generate automated issues (release notes, etc.)
    if reporter_type and reporter_type.lower() == "bot":
        return True, "bot_reporter"

    # 2. Body too short — not a real report
    if body_length < 80:
        return True, "body_too_short"

    # 3. Labels explicitly marking noise
    if labels_str:
        issue_labels = {l.strip().lower() for l in labels_str.split("|")}
        noise_hit = issue_labels & NOISE_LABELS
        if noise_hit:
            return True, f"noise_label:{list(noise_hit)[0]}"

    # 4. Title is a question / support request
    for pattern in NOISE_TITLE_PATTERNS:
        if pattern.search(title):
            return True, "question_title"

    # 5. Body is only an environment complaint
    for pattern in NOISE_BODY_PATTERNS:
        if pattern.search(body):
            return True, "environment_only"

    return False, ""


# -----------------------------------------------------------------
# STEP 2b — QUALITY SCORING (soft signal, NOT a filter)
#
# Each issue receives a score 0–4 reflecting report quality.
# Low-scoring issues are kept but the score is stored as a variable
# for analysis (e.g., RQ1: "are energy issues better documented?")
# -----------------------------------------------------------------

# Patterns that indicate a high-quality, reproducible report
QUALITY_SIGNALS = {
    "has_numeric_unit": re.compile(
        r"\b\d+\s*(ms|s|sec|seconds?|minutes?|%|MB|GB|KB|CPU|fps|req/s|rps|ns)\b",
        re.IGNORECASE
    ),
    "has_reproduce_steps": re.compile(
        r"(steps? to reproduce|how to reproduce|to reproduce|reproduction steps?|"
        r"minimal (reproduc\w+|example)|repro steps?)",
        re.IGNORECASE
    ),
    "has_code_block": re.compile(
        r"```",
    ),
    "has_version_info": re.compile(
        r"(version|v\d+\.\d+|release|tag)[\s:]+[\w\.\-]+",
        re.IGNORECASE
    ),
}


def quality_score(body: str) -> tuple[int, list]:
    """
    Returns (score 0-4, list of signals present).
    Score = number of quality signals detected in the issue body.
    """
    found = []
    for signal_name, pattern in QUALITY_SIGNALS.items():
        if pattern.search(body):
            found.append(signal_name)
    return len(found), found

# ---------------------------------------------
# LOGGING SETUP
# ---------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

# UTF-8 file handler — always works on all platforms
_file_handler = logging.FileHandler(f"{OUTPUT_DIR}/miner.log", encoding="utf-8")

# Stream handler — force UTF-8 on Windows to avoid cp1252 UnicodeEncodeError
import sys
if sys.platform == "win32":
    _stream = open(sys.stdout.fileno(), mode="w", encoding="utf-8",
                   buffering=1, closefd=False)
else:
    _stream = sys.stdout
_stream_handler = logging.StreamHandler(stream=_stream)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[_file_handler, _stream_handler],
)
log = logging.getLogger(__name__)


# ---------------------------------------------
# GITHUB API HELPERS
# ---------------------------------------------

def get_headers():
    if not GITHUB_TOKEN:
        raise ValueError("GITHUB_TOKEN not set. Add it to .env or set as environment variable.")
    return {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def safe_get(url, params=None, retries=3):
    """GET request with rate-limit handling and retries."""
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=get_headers(), params=params, timeout=30)

            # Rate limit: wait and retry
            if r.status_code == 403 and "rate limit" in r.text.lower():
                reset_time = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
                wait = max(reset_time - int(time.time()), 10)
                log.warning(f"Rate limited. Waiting {wait}s ...")
                time.sleep(wait)
                continue

            if r.status_code == 404:
                log.warning(f"404 Not Found: {url}")
                return None

            r.raise_for_status()
            return r.json()

        except requests.exceptions.RequestException as e:
            log.error(f"Request error (attempt {attempt+1}): {e}")
            time.sleep(5 * (attempt + 1))

    return None


def get_repo_info(owner, repo):
    """Fetch basic repo metadata."""
    data = safe_get(f"https://api.github.com/repos/{owner}/{repo}")
    if not data:
        return {}
    return {
        "repo_full_name": data.get("full_name"),
        "repo_stars":     data.get("stargazers_count"),
        "repo_forks":     data.get("forks_count"),
        "repo_language":  data.get("language"),
        "repo_created":   data.get("created_at"),
        "repo_size":      data.get("size"),
        "open_issues":    data.get("open_issues_count"),
    }


def fetch_issues(owner, repo, max_issues):
    """Paginate through issues for a repo and return raw list."""
    issues = []
    page = 1
    per_page = 100

    with tqdm(total=max_issues, desc=f"{owner}/{repo}", unit="issue") as pbar:
        while len(issues) < max_issues:
            data = safe_get(
                f"https://api.github.com/repos/{owner}/{repo}/issues",
                params={
                    "state":    ISSUE_STATE,
                    "per_page": per_page,
                    "page":     page,
                    "filter":   "all",
                },
            )

            if not data:
                break

            # GitHub returns PRs in issues endpoint — filter them out
            real_issues = [i for i in data if "pull_request" not in i]

            if not real_issues:
                break

            issues.extend(real_issues)
            pbar.update(len(real_issues))
            page += 1

            if len(data) < per_page:
                break  # Last page reached

    return issues[:max_issues]


def parse_issue(raw, repo_meta):
    """Extract relevant fields from a raw GitHub issue dict."""
    labels = [lb["name"] for lb in raw.get("labels", [])]
    return {
        # Identifiers
        "repo":           repo_meta.get("repo_full_name"),
        "issue_number":   raw.get("number"),
        "issue_url":      raw.get("html_url"),

        # Content
        "title":          raw.get("title", ""),
        "body":           (raw.get("body") or "")[:3000],  # Truncate very long bodies

        # Metadata
        "state":          raw.get("state"),
        "labels":         "|".join(labels),
        "comments":       raw.get("comments", 0),
        "reactions":      raw.get("reactions", {}).get("total_count", 0),

        # Participants
        "reporter_login": raw.get("user", {}).get("login", ""),
        "reporter_type":  raw.get("user", {}).get("type", ""),  # User vs Bot

        # Timeline
        "created_at":     raw.get("created_at"),
        "updated_at":     raw.get("updated_at"),
        "closed_at":      raw.get("closed_at"),

        # PR linkage
        "linked_pr":      1 if raw.get("pull_request") else 0,

        # Assignees
        "assignees":      "|".join(a["login"] for a in raw.get("assignees", [])),
        "assignee_count": len(raw.get("assignees", [])),

        # Repo context
        **repo_meta,
    }


# ---------------------------------------------
# KEYWORD CLASSIFICATION ENGINE (OPTION 3)
# ---------------------------------------------

# Pre-compile all patterns once for performance
COMPILED_RULES = {
    category: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    for category, patterns in KEYWORD_RULES.items()
}


def classify_issue(title, body):
    """
    STEP 1 — Apply keyword rules to an issue.
    Returns:
        matched_categories (list): all categories that matched
        matched_keywords   (list): the specific patterns that triggered
        is_candidate       (bool): True if any category matched
    """
    text = f"{title} {body}"
    matched_categories = []
    matched_keywords   = []

    for category, patterns in COMPILED_RULES.items():
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                matched_categories.append(category)
                matched_keywords.append(match.group(0))
                break  # One match per category is enough

    return matched_categories, matched_keywords, len(matched_categories) > 0


def compute_ttr_days(created_at, closed_at):
    """Time-to-resolution in days."""
    if not created_at or not closed_at:
        return None
    try:
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        delta = datetime.strptime(closed_at, fmt) - datetime.strptime(created_at, fmt)
        return round(delta.total_seconds() / 86400, 2)
    except Exception:
        return None


# ---------------------------------------------
# OPTIONAL: LOAD REPOS FROM FILE
# ---------------------------------------------

def load_repos_from_file(filepath):
    """
    Load repos from a plain text file with one 'owner/repo' per line.
    Lines starting with # are treated as comments.
    """
    repos = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                repos.append(line)
    return repos


# ---------------------------------------------
# KEYWORD STATISTICS
# ---------------------------------------------

def compute_keyword_stats(all_issues_df):
    """Count how many issues each keyword category matched."""
    stats = []
    for category in KEYWORD_RULES:
        col = f"cat_{category}"
        if col in all_issues_df.columns:
            count = all_issues_df[col].sum()
            stats.append({"category": category, "matched_issues": count})
    return pd.DataFrame(stats)


# ---------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------

def main():
    log.info("=" * 60)
    log.info("GitHub Issue Miner — Keyword Rule Classification (Option 3)")
    log.info("=" * 60)

    if not GITHUB_TOKEN:
        log.error("GITHUB_TOKEN not set. Aborting.")
        return

    all_path       = f"{OUTPUT_DIR}/all_issues.csv"
    candidate_path = f"{OUTPUT_DIR}/candidate_issues.csv"
    stats_path     = f"{OUTPUT_DIR}/keyword_stats.csv"
    fn_sample_path = f"{OUTPUT_DIR}/false_negative_sample.csv"

    # -- Resume support: skip repos already saved -----------------
    done_repos = set()
    if os.path.exists(all_path):
        try:
            existing = pd.read_csv(all_path, usecols=["repo"])
            done_repos = set(existing["repo"].dropna().unique())
            log.info(f"Resuming -- {len(done_repos)} repos already in CSV.")
        except Exception:
            pass

    repos_to_run = [r for r in REPOS if r.strip() not in done_repos]
    log.info(f"Repos to process: {len(repos_to_run)} of {len(REPOS)}")

    for repo_slug in repos_to_run:
        parts = repo_slug.strip().split("/")
        if len(parts) != 2:
            log.warning(f"Invalid repo format: {repo_slug} -- skipping")
            continue

        owner, repo = parts
        log.info(f"\n-- Processing: {owner}/{repo}")

        repo_meta = get_repo_info(owner, repo)
        if not repo_meta:
            log.warning(f"Could not fetch metadata for {owner}/{repo} -- skipping")
            continue

        raw_issues = fetch_issues(owner, repo, MAX_ISSUES_PER_REPO)
        log.info(f"   Fetched {len(raw_issues)} issues")

        if not raw_issues:
            log.warning(f"   No issues found -- Issues may be disabled on this repo.")
            continue

        repo_rows       = []
        repo_step1      = 0
        repo_noise      = 0
        repo_candidates = 0

        for raw in raw_issues:
            row = parse_issue(raw, repo_meta)

            if row["comments"] < MIN_COMMENTS:
                continue

            row["ttr_days"] = compute_ttr_days(row["created_at"], row["closed_at"])

            # -- STEP 1: Broad keyword filter ----------------------
            cats, keywords, is_candidate = classify_issue(row["title"], row["body"])
            row["step1_match"]        = int(is_candidate)
            row["matched_categories"] = "|".join(cats)
            row["matched_keywords"]   = "|".join(keywords)
            row["category_count"]     = len(cats)
            if is_candidate:
                repo_step1 += 1

            for cat in KEYWORD_RULES:
                row[f"cat_{cat}"] = int(cat in cats)

            # -- STEP 2: Noise filter ------------------------------
            body_str = str(row.get("body") or "")
            noisy, noise_reason = is_noise(
                title         = row["title"],
                body          = body_str,
                labels_str    = row.get("labels", ""),
                body_length   = len(body_str),
                reporter_type = row.get("reporter_type", ""),
            )
            row["is_noise"]     = int(noisy)
            row["noise_reason"] = noise_reason
            row["is_candidate"] = int(is_candidate and not noisy)

            if noisy and is_candidate:
                repo_noise += 1
            if row["is_candidate"]:
                repo_candidates += 1

            # -- STEP 2b: Quality scoring --------------------------
            q_score, q_signals      = quality_score(body_str)
            row["quality_score"]    = q_score
            row["quality_signals"]  = "|".join(q_signals)

            repo_rows.append(row)

        log.info(f"   Step1 keyword matches  : {repo_step1}")
        log.info(f"   Removed by noise filter: {repo_noise}")
        log.info(f"   Final candidates       : {repo_candidates}")

        # -- Save this repo immediately ---------------------------
        if repo_rows:
            repo_df = pd.DataFrame(repo_rows)

            write_header = not os.path.exists(all_path)
            repo_df.to_csv(all_path, mode="a", header=write_header,
                           index=False, quoting=csv.QUOTE_ALL)

            cand_df = repo_df[repo_df["is_candidate"] == 1]
            if len(cand_df) > 0:
                write_header = not os.path.exists(candidate_path)
                cand_df.to_csv(candidate_path, mode="a", header=write_header,
                               index=False, quoting=csv.QUOTE_ALL)

            log.info(f"   >> Saved to CSV ({len(repo_df)} rows | {repo_candidates} candidates)")

    # -- Final summary --------------------------------------------
    if not os.path.exists(all_path):
        log.warning("No data collected.")
        return

    all_df       = pd.read_csv(all_path)
    candidate_df = pd.read_csv(candidate_path) if os.path.exists(candidate_path) else pd.DataFrame()

    step1_total  = int(all_df["step1_match"].sum()) if "step1_match" in all_df.columns else 0
    noise_total  = int(all_df["is_noise"].sum())    if "is_noise"    in all_df.columns else 0

    log.info(f"\n== FINAL PIPELINE SUMMARY ====================")
    log.info(f"Total issues collected   : {len(all_df)}")
    log.info(f"Step1 keyword matches    : {step1_total}  ({step1_total/max(len(all_df),1)*100:.1f}%)")
    log.info(f"Removed by noise filter  : {noise_total}")
    log.info(f"Final candidates         : {len(candidate_df)}  ({len(candidate_df)/max(len(all_df),1)*100:.1f}%)")
    if "quality_score" in all_df.columns and all_df["is_candidate"].sum() > 0:
        import numpy as np
        qs = all_df[all_df["is_candidate"] == 1]["quality_score"]
        log.info(f"Avg quality score        : {qs.mean():.2f} / 4.0")

    stats_df = compute_keyword_stats(all_df)
    stats_df.to_csv(stats_path, index=False)
    log.info(f"\n-- Keyword Category Breakdown ----------------")
    log.info(stats_df.to_string(index=False))

    rejected_df = all_df[all_df["is_candidate"] == 0]
    if len(rejected_df) > 0:
        n = min(FALSE_NEG_SAMPLE_N, len(rejected_df))
        fn_sample = rejected_df.sample(n=n, random_state=42)[
            ["repo", "issue_number", "issue_url", "title", "body", "labels", "ttr_days"]
        ].copy()
        fn_sample["manual_label"] = ""
        fn_sample["notes"]        = ""
        fn_sample.to_csv(fn_sample_path, index=False, quoting=csv.QUOTE_ALL)

    log.info(f"\n-- Output files -----------------------------")
    log.info(f"  {all_path}")
    log.info(f"  {candidate_path}")
    log.info(f"  {stats_path}")
    log.info(f"  {fn_sample_path}")
    log.info("\nDone. Next step: run llm_classifier.py on candidate_issues.csv")
if __name__ == "__main__":
    main()
