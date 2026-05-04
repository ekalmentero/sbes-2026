"""
Apply Researcher Corrections to classified_issues.csv
======================================================
Merges your manual labels from needs_manual_review.csv
into classified_issues.csv, creating a 'final_category'
column that overrides the LLM where you disagreed.

Run:
    python apply_corrections.py
"""

import pandas as pd

CLASSIFIED = 'output/classified_issues.csv'
REVIEW     = 'output/needs_manual_review.csv'

print("Loading files...")
classified = pd.read_csv(CLASSIFIED)
review     = pd.read_csv(REVIEW)

# Keep only rows where researcher provided a label
reviewed = review[
    review['your_category'].notna() &
    (review['your_category'].str.strip() != '')
].copy()
reviewed['your_category'] = reviewed['your_category'].str.strip().str.lower()

print(f"Classified issues      : {len(classified)}")
print(f"Manually reviewed      : {len(reviewed)}")

# Build correction map keyed by (repo, issue_number)
correction_map = reviewed.set_index(
    ['repo', 'issue_number']
)['your_category'].to_dict()

# Apply corrections
def apply_correction(row):
    key = (row['repo'], row['issue_number'])
    if key in correction_map:
        return correction_map[key]
    return row['llm_category']

classified['final_category']    = classified.apply(apply_correction, axis=1)
classified['final_is_relevant'] = classified['final_category'] != 'not_relevant'
classified['was_corrected']     = classified.apply(
    lambda row: correction_map.get((row['repo'], row['issue_number']),
                row['llm_category']) != row['llm_category'],
    axis=1
)

# Save
classified.to_csv(CLASSIFIED, index=False)

# Summary
corrections_made = classified['was_corrected'].sum()
print(f"\nCorrections applied    : {corrections_made}")
print(f"Relevant issues (final): {classified['final_is_relevant'].sum()}")
print(f"Not relevant (final)   : {(~classified['final_is_relevant']).sum()}")

print(f"\nFinal category distribution:")
print(classified['final_category'].value_counts().to_string())

print(f"\nDone. Use 'final_category' column for all analysis.")
print(f"File saved: {CLASSIFIED}")
