# Reproduce the Dynasty FKN centroid submission

The frozen method is [`original_text_cbf_7fields`](SUBMISSION_METHOD_FREEZE.md).
It uses the published Session 2 Encoder at
[`b3db2413`](https://github.com/ManuylovPI/RecSys-Project-Team-Dynasty/commit/b3db24130c4061e8b07907d7b0db473106e268a9).
The seven-field TF-IDF corpus is fitted on all eligible assets. Each user's
centroid weights asset vectors by strictly past Buy counts. Ranking preserves
the published ISIN tie-break and popularity fallback.

## Clean-checkout commands

Use **CPython 3.12.12**, `unzip`, and `shasum`. The checksum is sensitive to
floating-point accumulation in the published scorer: Python 3.11 did not
reproduce the frozen rankings. Set `PYTHON` to the path to CPython 3.12.12.
No Python dependencies or model weights are required. Obtain the instructor's
`FAR_Trans_FKN_Final.zip` and the [official FAR-Trans data](https://researchdata.gla.ac.uk/1658/).
Set the paths below to the instructor's ZIP and the extracted data directory
containing `transactions.csv`, `asset_information.csv`, `customer_information.csv`,
and `close_prices.csv`. Run from the checkout root:

```sh
set -eu
ARCHIVE=/absolute/path/to/FAR_Trans_FKN_Final.zip
DATA=/absolute/path/to/FAR-Trans
PYTHON=/absolute/path/to/python3.12
"$PYTHON" -B -c 'import platform, sys; assert platform.python_implementation() == "CPython" and sys.version_info[:3] == (3, 12, 12), sys.version'
mkdir -p .local outputs
unzip -n "$ARCHIVE" -d .local
PACKAGE=.local/FAR_Trans_FKN_Final

"$PYTHON" -B reconstruct_fkn_development_protocol.py --data "$DATA" --starter "$PACKAGE/far_trans_starter"
"$PYTHON" -B prepare_fkn_ranking_inputs.py --archive "$ARCHIVE" --package "$PACKAGE" --data "$DATA" \
  --output outputs/fkn_ranking_protocol.json > outputs/fkn_ranking_protocol_receipt.json
"$PYTHON" -B run_submission_centroid.py --protocol outputs/fkn_ranking_protocol.json --data "$DATA" \
  --starter "$PACKAGE/far_trans_starter" --output outputs/fkn_final_centroid
shasum -a 256 -c <<'CHECKSUM'
6e5b4697c62d137ee51f95d7790b77908584f2632fe8a13cc7fa449a0c19c871  outputs/fkn_final_centroid/predictions.csv
CHECKSUM
```

The first Python command reconstructs `outputs/session2_seed42/protocol.json`
from as-of eligibility and the first 100 warm users in the starter's seed-42
hash order. Its canonical protocol hash must be
`50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417`.
The official adapter uses that protocol to confirm disjoint cohorts. It checks
package and data integrity and produces an ordered, ranking-only input for all
500 official users and 785 eligible assets at the 2021-09-01 cutoff.

These commands do not call the evaluator or construct evaluation labels.
Raw source files are streamed for the published as-of rules and hashed in full
for release verification. Only pre-cutoff events contribute to the profiles.
The final runner writes one read-only CSV (`method,user_id,rank,ISIN`, 5,000
data rows) and `prediction_freeze.json` with the command, hashes and timings.

The existing official evaluator report confirmed the checksum above and
nDCG@10 of **0.051771696642810255** across 500 users and
**0.364589412977537** across 71 users with nonempty labels. Checking the CSV
digest reproduces the exact evaluated submission without rescoring it.
