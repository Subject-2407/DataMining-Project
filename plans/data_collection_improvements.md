# Data Collection Improvements (Steam API Ingestion)

**Scope:** Data collection only (Chapter 1: Steam API ingestion). Preprocessing, features and modeling are out of scope for this document.
**Status:** Implemented in notebook (manual off-machine backup still pending)
**Dataset:** `data/raw/big_walk_reviews_raw.parquet` / `.csv` (36,830 English reviews, scraped `2026-11-26T14:46:45 UTC`)

---

## Summary of Decisions

| # | Item | Decision |
|---|---|---|
| 1 | Snapshot bias (edited / deleted reviews) | **Adopted**: write the limitation + run a robustness check |
| 2 | Re-scrape later for a longer recovery window | Not adopted |
| 3 | Scrape all languages | Not adopted (English-only scope stays as is) |
| 4 | Archive the raw data | **Adopted** |
| 5 | Hash `author_steamid` | **Adopted** |
| 6 | Justify completeness by count match, not `day_range` | **Adopted** |

---

## 1. Snapshot Bias (Edited & Deleted Reviews)

### Problem
The Steam API returns each review **as it looks at scrape time** (Nov 26). The posting date (`timestamp_created`) is the original one, but the review text and `voted_up` are the latest version.
- **Edited reviews:** the original text and vote are overwritten. Steam keeps no edit history.
- **Deleted reviews:** completely missing and can't be counted.
- Neither can be recovered through the Steam API, and re-scraping doesn't help.

Measured in the current raw data (edited = `timestamp_updated > timestamp_created + 300`):

| Group | Definition | Count | Note |
|---|---|---:|---|
| All edited | `timestamp_updated > timestamp_created + 300` | 3,007 | |
| **Group A** | Posted **before** Nov 9, edited **on/after** Nov 9 | 1,068 | 164 are now negative; content may concern the controversy even though they sit in the `P0_Pre_Controversy` baseline |
| **Group B** | Posted **on/after** Nov 9 and edited | 274 | 202 are now positive; their original vote is unknown |

**Expected direction of bias:** backlash reviewers are the most likely to edit or delete, so the backlash is probably **underestimated**. Shock metrics should be treated as **conservative (lower bound)** estimates.

### Action 1.1: Write the limitation (required)
Add a limitation paragraph to the methodology/limitations section covering:
- Data is a single snapshot taken on `2026-11-26`.
- Edits replace the original text and vote, and deleted reviews are unobservable.
- Likely effect: the backlash peak and excess negative reviews are underestimated, so reported figures are lower bounds.

Draft text:
> Reviews were collected in a single snapshot on 26 November 2026. Because the Steam API returns only the current version of each review, reviews edited after posting reflect their latest text and recommendation, and reviews deleted before collection are not observable. Since backlash reviewers are the most likely to revise or remove their reviews, the reported shock magnitude and excess negative reviews should be interpreted as conservative lower-bound estimates.

### Action 1.2: Robustness check using `timestamp_updated` (required)
Keep **all reviews in the main analysis**. Re-run the key results under stricter variants and compare them. Do **not** remove edited reviews permanently, because that introduces its own selection bias.

| Variant | Data | Purpose |
|---|---|---|
| **Main** | All reviews | Headline results |
| **R1** | Exclude Group A (1,068) | Cleaner pre-controversy baseline |
| **R2** | Exclude Group A + Group B (1,342) | Remove all crisis-related edits |

Metrics to compare across variants (Chapter 4A outputs):
- Baseline negative rate (pre-T1)
- Peak negative rate (6h bins)
- Shock magnitude (Δ negative rate) and excess negative reviews
- Onset velocity (hours from T1 / T2)
- Recovery half-life (λ, t½)
- PELT / CUSUM change-point locations

Interpretation:
- **Similar results:** report "results are robust to review edits".
- **Large differences:** report it as a finding and discuss it.

Output: one comparison table (Main vs R1 vs R2) included in the results or appendix.

---

## 4. Archive the Raw Data

### Problem
Steam data changes over time (edits, deletions), so the scrape **cannot be reproduced**. The current raw files are the only copy of this snapshot. The raw API JSON responses were not saved.

### Actions
- [ ] Keep `data/raw/big_walk_reviews_raw.parquet`, `big_walk_reviews_raw.csv` and `scrape_manifest.json` permanently. Never overwrite them (keep `FORCE_RESCRAPE = False`).
- [ ] Store a read-only backup copy outside the working folder (e.g. Google Drive or an external drive).
- [ ] Verify the backup against the SHA-256 hashes in `scrape_manifest.json`:
  - Parquet: `ca5a60198ed2a7765bc5fbaf8c26a3a65d20b0157ce72f56f744c2b65b9a004b`
  - CSV: `a5947f33c4862416d23a7b35b8a9ea4b8aa0b8222b3d2cd4964ba2090795bfae`
- [ ] For any future scrape, also save the raw JSON response for each page (e.g. `data/raw/pages/page_0001.json`) before flattening.

---

## 5. Hash `author_steamid`

### Problem
`author_steamid` directly identifies real Steam users. It's needed for analysis (e.g. grouping by author) but must not appear in shared or published data.

### Actions
- [ ] Replace `author_steamid` with a salted SHA-256 hash (e.g. `author_id_hash`) in every dataset that is shared outside the team (raw CSV/Parquet, and the clean Parquet if the column is carried over).
- [ ] Keep the salt private: not in the notebook, not in the repo (e.g. an environment variable or local file listed in `.gitignore`).
- [ ] Keep the unhashed raw files private (local/backup only).
- [ ] State in the methodology/ethics section that user identifiers were pseudonymized before analysis output and sharing.

---

## 6. Justify Completeness by Count Match (Not `day_range`)

### Problem
The write-up shouldn't claim that `day_range = 150` is what made the collection reach launch day. Its exact behavior on `IUserReviewsService/GetAppReviews/v1/` has not been verified against Steam documentation, and in the older Steam reviews API `day_range` only applies to certain `filter` settings.

### Evidence of completeness to use instead
From `scrape_manifest.json` (`query_summary` vs collected rows):

| Count | Steam `query_summary` | Collected | Difference |
|---|---:|---:|---:|
| Total | 36,833 | 36,830 | −3 |
| Positive | 35,077 | 35,075 | −2 |
| Negative | 1,756 | 1,755 | −1 |

Coverage: 36,830 / 36,833 ≈ **99.99%**, date range `2026-08-04T13:07:09Z` to `2026-11-26T14:30:48Z`, 369 pages, 0 duplicates.

### Actions
- [ ] In the methodology, justify completeness using the count match above.
- [ ] Describe `day_range` and `num_per_page` as query settings only, without claiming they guarantee coverage.
- [ ] Explain the 3-review gap as reviews likely deleted or hidden between Steam computing `query_summary` and the end of pagination (it is not caused by local filtering, since deduplication dropped 0 rows).

Draft text:
> All English-language reviews were retrieved via cursor pagination until the cursor was exhausted (369 pages, no row cap). The collected 36,830 reviews match 99.99% of the 36,833 total English reviews reported by Steam's `query_summary` at collection time. The 3-review difference is attributed to reviews removed or hidden during collection.

---

## Checklist

- [x] 1.1 Limitation paragraph written (Chapter 1 Markdown in `notebooks/big_walk_kdd_pipeline.ipynb`)
- [x] 1.2 Robustness check (Main / R1 / R2) implemented and comparison table produced (Chapter 4A)
- [ ] 4 Raw data backed up externally and SHA-256 verified (local Parquet SHA-256 verified `True`; `save_raw_pages=True` added for future scrapes; external backup pending user copy)
- [x] 5 `author_steamid` hashed (`author_id_hash`) in `big_walk_reviews_clean.parquet`; `.steamid_salt` added to `.gitignore`
- [x] 6 Completeness justified by count match in Chapter 1 Markdown and code output
