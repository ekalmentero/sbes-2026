# Replication Package

**Sustainability Concerns in Open Source Software: A Multi-Domain Mining Study of GitHub Issues**

Submitted to SBES 2026 — 40th Brazilian Symposium on Software Engineering.

---

## Contents

| File | Description |
|------|-------------|
| `scripts/github_issue_miner.py` | Collects issues from GitHub and applies keyword + noise filter |
| `scripts/llm_classifier.py` | Classifies candidates using Claude Haiku |
| `scripts/apply_corrections.py` | Applies manual corrections to LLM output |
| `scripts/analysis.py` | Produces all tables and figures in the paper |
| `data/candidate_issues.csv` | 6,849 issues after filtering |
| `data/classified_issues.csv` | 4,386 sustainability-related issues (final dataset) |
| `data/needs_manual_review.csv` | 208 issues reviewed manually (κ = 0.746) |
| `data/false_negative_sample.csv` | 200 rejected issues reviewed for recall (FN = 5.5%) |
| `taxonomy/keyword_patterns.csv` | 10 categories and 80+ regex patterns |
| `taxonomy/classification_guidelines.md` | Decision rules used during manual review |

---

## Setup

```bash
pip install requests pandas tqdm python-dotenv anthropic scipy matplotlib seaborn scikit-learn
```

Create a `.env` file:

```
GITHUB_TOKEN=your_token_here
ANTHROPIC_API_KEY=your_key_here
```

---

## Reproducing the Results

To reproduce tables and figures using the provided data:

```bash
python scripts/analysis.py
```

To reproduce the full pipeline from scratch:

```bash
python scripts/github_issue_miner.py   # ~8 hours
python scripts/llm_classifier.py       # ~90 min, ~USD 2
python scripts/apply_corrections.py
python scripts/analysis.py
```

---

## Notes

- `all_issues.csv` (87,711 rows) is not included due to size. It is reproduced by running `github_issue_miner.py`.
- Three repositories hit GitHub's pagination limit: `rust-lang/rust` (1,862), `curl/curl` (1,634), `facebook/react-native` (1,341). Acknowledged as a threat to construct validity in the paper.
- Re-running `llm_classifier.py` incurs Anthropic API costs (~USD 2). The classified dataset is provided to avoid this.

---

## License

CC BY 4.0 — free to use with attribution.
