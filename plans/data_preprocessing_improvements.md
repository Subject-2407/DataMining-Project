# Data Preprocessing Improvements (Chapter 2)

**Scope:** Data preprocessing only (Chapter 2: attrition filters, text cleaning and phase segmentation). Data collection, feature engineering (Chapter 3) and modeling are out of scope.
**Status:** Implemented in notebook & verified (T1/T2 `[CITATION NEEDED]` placeholders remain for user citations)
**Code location:** `notebooks/big_walk_kdd_pipeline.ipynb`, Chapter 2 code cell (`strip_bbcode_and_urls`, `_is_non_english_noise`, `_build_text_clean`, `preprocess_reviews`, `segment_phases`)
**Audit evidence:** numbers below come from re-running the notebook's own Chapter 2 code on `data/raw/big_walk_reviews_raw.csv` (audit script kept in the conversation's scratch folder).

---

## Summary of Decisions

| # | Item | Decision | Affects |
|---|---|---|---|
| 1 | Short-review filter removes real one-word reviews | **Adopted** | Row count, `text_vader`, `text_clean` |
| 2 | Contractions without apostrophes not expanded | **Adopted** | `text_clean` |
| 3 | "A.I." not recognized as `ai` | **Adopted** | `text_clean` |
| 4 | Negation attached to the wrong word; other negators ignored | **Adopted** | `text_clean` |
| 5 | Decorative Unicode text wrongly removed as non-English | **Adopted** | Row count, `text_vader`, `text_clean` |
| 6 | Latin-script non-English reviews slip through (~54) | Not adopted (report as negligible, ~0.16%) | — |
| 7 | Phase boundaries need justification | **Adopted** | `phase` (documentation + sensitivity check) |
| 8 | Lemmatizer without part-of-speech tags | Not adopted | — |

Note: items 2–4 change only `text_clean` (TF-IDF input). `text_vader` stays untouched by them because VADER handles contractions and negation itself.

---

## Target Processing Order

```
review
  -> [5] Unicode normalization (NFKC + strip combining marks)
  -> strip BBCode + URLs                                   => text_vader
  -> 1a duplicate recommendationid filter
  -> 1b [1] empty / non-lexical filter (0 alphabetic tokens)
  -> 1c non-English filter (now sees normalized text)
  -> text_clean pipeline:
       lowercase
       -> contractions (with apostrophe + [2] without apostrophe)
       -> domain canonicalization (+ [3] A.I. -> ai)
       -> tokenize, keeping punctuation as scope markers
       -> lemmatize word tokens
       -> [4] negation scoping (punctuation-bounded, max 3 tokens)
       -> drop punctuation markers                         => text_clean
  -> [7] phase segmentation (documented boundaries)
```

---

## 1. Keep One-Word Reviews

### Problem
Rule `1b_Empty_Or_ASCII_Art` drops reviews with **fewer than 2** alphabetic tokens. Of the **2,447** dropped reviews:
- **1,983** are real one-word reviews (e.g. "boring", "bad", "peak")
- **464** have no alphabetic token at all (true empty / symbol-only / ASCII art)

Dropped reviews are almost all positive (only 68 negative), so the cleaned corpus overstates negativity. For example, the crisis-period (from Nov 9) negative rate rises from about **7.6%** (raw) to about **8.1%** (cleaned).

### Change
- Filter condition: `alpha_counts < 2` becomes `alpha_counts < 1` (i.e. drop only reviews with **0** alphabetic tokens, or empty after BBCode/URL removal).
- Rename the stage: `1b_Empty_Or_ASCII_Art` becomes `1b_Empty_Or_Non_Lexical`, and update its `rule` description and the Chapter 2 markdown.

### Expected result
- About **464** dropped at stage 1b instead of 2,447.
- Cleaned corpus grows from **34,366** to about **36,350** (exact value depends on stage 1c after item 5).

---

## 2. Expand Contractions Written Without Apostrophes

### Problem
`CONTRACTION_PATTERNS` only match forms with an apostrophe (`don't`, `can’t`). Apostrophe-less forms stay as single tokens, so their negation is never detected:

| Token | Count |
|---|---:|
| `dont` | 341 |
| `cant` | 244 |
| `didnt` | 111 |
| `isnt` | 91 |
| `wont` | 87 |
| `doesnt` | 57 |

### Change
Add patterns (applied after lowercasing, before domain canonicalization):

| Pattern | Replacement |
|---|---|
| `\bdont\b`, `\bdoesnt\b`, `\bdidnt\b` | `do not`, `does not`, `did not` |
| `\bisnt\b`, `\barent\b`, `\bwasnt\b`, `\bwerent\b` | `is not`, `are not`, `was not`, `were not` |
| `\bcant\b`, `\bcouldnt\b`, `\bwouldnt\b`, `\bshouldnt\b` | `can not`, `could not`, `would not`, `should not` |
| `\bwont\b` | `will not` |
| `\bhavent\b`, `\bhasnt\b`, `\bhadnt\b` | `have not`, `has not`, `had not` |
| `\baint\b` | `is not` |

Exclude ambiguous forms that are also normal English words: `im`, `ill`, `its`, `well`, `were`, `shell`, `id`, `hell`.

---

## 3. Canonicalize "A.I." to `ai`

### Problem
11 reviews write "A.I.". Tokenization splits it into `a` and `i`, so the most important term for this topic disappears from those reviews.

### Change
Add to `DOMAIN_CANONICAL_PATTERNS` (applied to lowercased text, before tokenization):
- `\ba\.\s?i\.?(?![a-z])` becomes `ai`

Check that common phrases are not matched by mistake (e.g. "a. i went" at a sentence boundary is extremely rare; spot-check matched reviews).

---

## 4. Fix Negation Scope

### Problem
The current rule replaces `not X` with `not_X` using only the very next token. Two issues:
- The next token is often a function word: `not_a` (445), `not_be` (374), `not_the` (269). In "not a good game", `good` stays un-negated.
- Other negators are ignored: `no` (2,527), `never` (1,468), `nothing` (723), `without` (1,066).

TF-IDF bigrams (`ngram_range=(1, 2)`) already partly compensate, which is why this is medium rather than high priority.

### Change
Replace the one-token join with **punctuation-bounded negation scoping** (classic approach from sentiment analysis, e.g. Pang, Lee & Vaithyanathan, 2002):

1. **Negators:** `not`, `no`, `never`, `nothing`, `nobody`, `none`, `neither`, `nor`, `without`, `cannot`.
2. **Scope:** after a negator, prefix `not_` to the following word tokens until **either** a punctuation mark (`. , ! ? ; :`) **or** a maximum of **3** tokens. The cap matters because many Steam reviews have little or no punctuation.
3. **Negator token:** keep the negator itself as a token (so `no` and `never` remain features). Drop the bare `not`, since its information is carried by the prefixes, consistent with current behavior.
4. **Nested negators:** a new negator inside a scope restarts the scope (no double prefix such as `not_not_x`).
5. **Order:** this has to happen **before punctuation is stripped**. Tokenize with punctuation kept as scope markers, lemmatize the word tokens, apply scoping, then drop the punctuation markers.

Example:
| Input | Current `text_clean` | New `text_clean` |
|---|---|---|
| "not a good game, but fun" | `not_a good game but fun` | `not_a not_good not_game but fun` |
| "never buying again" | `never buying again` | `never not_buying not_again` |
| "dont recommend" | `dont recommend` | `not_recommend` (with item 2) |

### Side effect to check
`_suggest_stance_label` (the annotation pre-label helper) uses patterns `not_slop` and `not_genai`. After this change, re-check that these patterns still fire as intended (e.g. "not slop" still produces `not_slop`; "not ai slop" now produces `not_ai_slop`), and update the patterns if needed.

---

## 5. Unicode Normalization Before Filtering

### Problem
The non-English filter (`1c_Non_English_Noise`) wrongly removes English reviews written with decorative Unicode, for example:
- Strikethrough: "O̶u̶t̶s̶t̶a̶n̶d̶i̶n̶g̶ ̶g̶a̶m̶e̶ ̶t̶h̶a̶t̶ ̶t̶a̶s̶k̶s̶ ̶y̶o̶u̶..."
- Styled italic letters: "pretty good for a 𝘔𝘺𝘴𝘵 𝘖𝘯𝘭𝘪𝘯𝘦 ripoff"

The same characters also end up as junk in `text_clean` for reviews that pass the filter.

### Change
Normalize at the start of `strip_bbcode_and_urls` (so both text tracks and all filters see normalized text):
1. `unicodedata.normalize("NFKC", text)`: converts styled letters (𝘔 → M), full-width characters, ligatures and similar to plain forms.
2. Strip combining marks (e.g. U+0336 strikethrough): decompose with NFD, remove characters in category `Mn`, then recompose with NFC.

Notes:
- Emoji and Steam emoticons (`:steamhappy:`) are unaffected.
- Stripping combining marks also removes accents (é → e). That's acceptable for an English-only corpus.
- Real non-Latin reviews (Russian, Thai and others) stay non-ASCII after normalization, so they are still removed by stage 1c.
- Strikethrough often signals sarcasm or retraction ("~~Outstanding~~ game"). Optionally record a `has_strikethrough` flag **before** stripping, for possible later use. That flag itself belongs to feature engineering and is out of scope here.

### Expected result
Fewer than the current 17 reviews dropped at stage 1c; the decorative-English cases are kept.

---

## 7. Justify and Stress-Test Phase Boundaries

### Problem
The five phase cut-offs in `segment_phases` are hard-coded without cited sources. P1 is only 30 hours long with 92 reviews.

| Phase | UTC start | UTC end | Reviews (current) |
|---|---|---|---:|
| `P0_Pre_Controversy` | 2026-08-04 00:00 | 2026-11-08 23:59:59 | 27,491 |
| `P1_IGF_Trigger` | 2026-11-09 00:00 | 2026-11-10 05:59:59 | 92 |
| `P2_FAQ_Backlash_Peak` | 2026-11-10 06:00 | 2026-11-11 23:59:59 | 1,313 |
| `P3_CounterWave_Debate` | 2026-11-12 00:00 | 2026-11-15 23:59:59 | 1,183 |
| `P4_PostCrisis_Recovery` | 2026-11-16 00:00 | onward | 4,287 |

### Actions

**7.1 Document a source for each boundary (required).**
In the Chapter 2 markdown and the methodology section, add a table giving, for each boundary, the event it marks and a citation:
- `T1` (Nov 9 00:00 UTC): IGF nomination / first AI accusations. Cite the news article or post and its timestamp.
- `T2` (Nov 10 06:00 UTC): developer FAQ publication. Cite the FAQ and its timestamp.
- Nov 12 00:00 and Nov 16 00:00: state whether these mark specific events or are analyst-chosen windows. If analyst-chosen, say so explicitly and explain the rationale.

Existing data-driven support to mention:
- The 6-hour PELT detected a structural break at exactly **2026-11-10 06:00 UTC** (= `T2`).
- The daily PELT detected breaks at **2026-11-10**, **2026-11-13** (close to the P3 start) and **2026-11-21** (inside P4).

**7.2 Sensitivity check (recommended).**
Shift each boundary by **±6 h** and **±12 h** (one at a time) and recompute:
- review count and negative rate per phase
- any phase-based results used downstream (e.g. phase composition of the annotation sample)

Report one table. If phase-level conclusions hold, write "results are robust to the choice of phase boundaries".

**7.3 Small P1 (note).**
P1 has 92 reviews (and only 2 in the current annotation sample). For analyses that need sample size, either merge P1 into P2 as a combined "trigger + backlash" phase, or report P1 results as descriptive only. State the choice explicitly.

---

## Implementation Notes

- **Regenerating outputs:** the notebook only writes `data/processed/big_walk_reviews_clean.parquet` and `data/annotation/annotation_candidates.csv` when they **don't already exist** (or when `FORCE_RESCRAPE = True`). Do **not** use `FORCE_RESCRAPE` for this, because it also re-scrapes Steam and would overwrite the raw snapshot (see `plans/data_collection_improvements.md`, item 4). Add a separate flag (e.g. `FORCE_REPROCESS = True`) that regenerates only the clean parquet and the annotation candidates.
- **Annotation sample:** items 1–5 change the cleaned data, so the 390 annotation candidates will be re-drawn. `gold_label` is still empty, so nothing is lost, but do this **before** starting manual labeling.
- **Attrition audit:** the stage name and counts for 1b (and the count for 1c) change. Update the Chapter 2 markdown, `plans/iteration_1_modules_a_b_plan.md` (section 4.1) and any write-up text that cites 34,366.
- **Tests:** `tests/test_pipeline_integrity.py` checks `30000 <= len(clean_df) <= len(raw_df)` and does not check stage names, so it should still pass. Add unit tests for the new rules (see below).

---

## Verification

Unit-level checks (add to `tests/test_pipeline_integrity.py`):
- [ ] One-word review "boring" is **kept**; empty / symbol-only reviews are dropped.
- [ ] `"dont recommend"` becomes `not_recommend`.
- [ ] `"A.I. slop"` contains the token `ai` (or `ai_slop` if canonicalized together).
- [ ] `"not a good game, but fun"` becomes `not_a not_good not_game but fun`.
- [ ] Negation scope stops at punctuation and after 3 tokens.
- [ ] `"𝘔𝘺𝘴𝘵 𝘖𝘯𝘭𝘪𝘯𝘦"` normalizes to `"Myst Online"`; strikethrough text is kept and readable.
- [ ] A Russian or Thai review is still dropped by stage 1c.

Corpus-level checks:
- [ ] Stage 1b drops ~464 reviews; cleaned corpus ≈ 36,350.
- [ ] Token counts of `dont`, `cant`, `didnt`, `isnt`, `wont`, `doesnt` in `text_clean` are 0.
- [ ] Counts of `not_a`, `not_the`, `not_be` drop relative to content-word negations such as `not_good`, `not_recommend`.
- [ ] Phase table and sensitivity table produced (item 7).

---

## Checklist

- [x] 1 Short-review filter changed to 0 alphabetic tokens; stage renamed (`1b_Empty_Or_Non_Lexical`)
- [x] 2 Apostrophe-less contractions expanded (`dont`, `cant`, `didnt`, `isnt`, `wont`, `doesnt`, etc.)
- [x] 3 "A.I." canonicalized to `ai` (prior to `ai_slop` / `genai`)
- [x] 4 Punctuation-bounded negation scoping (max 3 tokens, extended negator list); pre-label patterns updated (`\bnot_(?:ai_)?slop\b`)
- [x] 5 Unicode NFKC normalization + combining-mark (`Mn`) stripping before filters
- [ ] 7.1 Phase boundary sources documented (P3/P4 analyst rationale + PELT breaks documented; T1/T2 have `[CITATION NEEDED]` placeholders to fill in)
- [x] 7.2 Phase boundary sensitivity check (±6 h / ±12 h)
- [x] 7.3 P1 handling decided and stated (5-phase schema preserved; P1 marked descriptive-only)
- [x] `FORCE_REPROCESS` flag added; clean parquet (`36,349` rows) and annotation candidates (`390` rows) regenerated
- [x] Unit tests added and passing (`pytest tests/test_pipeline_integrity.py`: 9 passed)
