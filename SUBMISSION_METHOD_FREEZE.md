# Dynasty submission method freeze

**Frozen method:** `original_text_cbf_7fields` (count-weighted TF-IDF centroid),
based on the completed 100-user June 2021 development evaluation. No official
cohort predictions or evaluation had been run when this decision was recorded.

| Development method | nDCG@10, all 100 | nDCG@10, 11 nonempty |
|---|---:|---:|
| Count-weighted TF-IDF centroid | 0.0303 | 0.2756 |
| Human-reviewed seed-42 Qwen | 0.0270 | 0.2451 |
| Matched template | 0.0248 | 0.2253 |

The centroid had the highest mean on both development denominators and is
deterministic without model inference or human review at generation time.
This is a development-based selection, not evidence of an official-cohort gain.

Use the unmodified `asset_text`, `normalize`, `FIELDS`, and
`TextQueryScorer.centroid` from team commit
`b3db24130c4061e8b07907d7b0db473106e268a9`. Fit on the full eligible asset
corpus, use deduplicated strictly pre-cutoff Buy-event counts, and preserve
the published score order, ISIN tie-break and popularity fallback.

Development evidence: `outputs/session2_seed42/human_reviewed_development/`.
SHA-256 of `metrics.json`:
`752f45ee42dbf5a9d6f985d604f5a06b9f94f021709436d18a9455035aeeeca5`.
SHA-256 of `audit_receipt.json`:
`f6947571ba22ef57f7bbe39385ecba7008f9c4c430f6f3ae806df8cad4616fc8`.
