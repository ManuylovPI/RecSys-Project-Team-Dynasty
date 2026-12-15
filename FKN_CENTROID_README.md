# Reproduce the Dynasty centroid

The frozen method is [`original_text_cbf_7fields`](SUBMISSION_METHOD_FREEZE.md).
It uses the published Session 2 Encoder at
[`b3db2413`](https://github.com/ManuylovPI/RecSys-Project-Team-Dynasty/commit/b3db24130c4061e8b07907d7b0db473106e268a9).
The seven-field TF-IDF corpus is fitted on all eligible assets. Each user's
centroid weights asset vectors by strictly past Buy counts. Ranking preserves
the published ISIN tie-break and popularity fallback.

## GSB v2 on PowerShell

Run from the checkout root. The commands use the local Codex CPython 3.12.14.
Set `$python` to another CPython 3.12 executable if needed. Keep the recorded
Python build when reproducing the CSV digest. The earlier FKN digest below was
produced with CPython 3.12.12.

```powershell
$ErrorActionPreference = 'Stop'
$python = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$package = (Resolve-Path -LiteralPath '..\work\gsb-final-planning\gsb\FAR_Trans_GSB_Final_433_v2').Path
$archive = (Resolve-Path -LiteralPath '..\work\gsb-final-planning\FAR_Trans_GSB_Final_433_v2.zip').Path
$data = (Resolve-Path -LiteralPath '..\recsys-session3\data\FAR-Trans').Path
$starter = Join-Path $package 'far_trans_starter'
$evaluator = Join-Path $package 'fkn_final_evaluate.py'
$run = Join-Path $PWD.Path 'outputs\gsb_v2_centroid'
$ranking = Join-Path $run 'ranking_protocol.json'
$submission = Join-Path $run 'submission'
$predictions = Join-Path $submission 'predictions.csv'

function Invoke-GsbPython {
    & $python -B @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE." }
}

Invoke-GsbPython -c "import sys; assert sys.implementation.name == 'cpython' and sys.version_info[:2] == (3, 12), sys.version"
if (Test-Path -LiteralPath $run) { throw "Choose a fresh run directory. $run already exists." }
New-Item -ItemType Directory -Path $run -Force | Out-Null
$commit = git rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw 'Unable to record the source commit.' }
[IO.File]::WriteAllText("$run\source_commit.txt", "$commit`n")
git diff --binary "--output=$run\worktree.patch" HEAD
if ($LASTEXITCODE -ne 0) { throw 'Unable to record the worktree diff.' }

if (-not (Test-Path -LiteralPath 'outputs\session2_seed42\protocol.json')) {
    Invoke-GsbPython reconstruct_fkn_development_protocol.py --data $data --starter $starter
}
$receipt = Invoke-GsbPython prepare_fkn_ranking_inputs.py --archive $archive --package $package --data $data --output $ranking
[IO.File]::WriteAllLines("$run\ranking_protocol_receipt.json", [string[]]$receipt)

$referenceCsv = Join-Path $package 'reference_metrics\predictions.csv'
$reference = Invoke-GsbPython $evaluator --data-dir $data --predictions $referenceCsv --method latest_buy
[IO.File]::WriteAllLines("$run\latest_buy_evaluation.json", [string[]]$reference)
$referenceResult = ConvertFrom-Json -InputObject ($reference -join "`n")
if ($referenceResult.metrics.users -ne 433 -or
    [Math]::Abs($referenceResult.metrics.ndcg_at_10 - 0.5017324973355878) -gt 1e-12) {
    throw 'The latest_buy score does not match the official reference.'
}

Invoke-GsbPython run_submission_centroid.py --protocol $ranking --data $data --starter $starter --output $submission
if (@(Import-Csv -LiteralPath $predictions).Count -ne 4330) { throw 'Expected 4,330 data rows.' }
$digest = (Get-FileHash -LiteralPath $predictions -Algorithm SHA256).Hash.ToLowerInvariant()
[IO.File]::WriteAllText("$run\predictions.sha256", "$digest  submission/predictions.csv`n")
Write-Output $digest

$official = Invoke-GsbPython $evaluator --data-dir $data --predictions $predictions
[IO.File]::WriteAllLines("$run\official_evaluation.json", [string[]]$official)
if ((ConvertFrom-Json -InputObject ($official -join "`n")).predictions_sha256 -cne $digest) {
    throw 'The evaluator scored a different CSV digest.'
}
```

| Run artifact | Path |
|---|---|
| Ranking inputs and validation | `outputs/gsb_v2_centroid/ranking_protocol.json`, `outputs/gsb_v2_centroid/ranking_protocol_receipt.json` |
| Run configuration, fallback counts and CSV hash | `outputs/gsb_v2_centroid/submission/prediction_freeze.json` |
| Exact submission and SHA-256 | `outputs/gsb_v2_centroid/submission/predictions.csv`, `outputs/gsb_v2_centroid/predictions.sha256` |
| Reference evaluator output | `outputs/gsb_v2_centroid/latest_buy_evaluation.json` |
| Submission evaluator output | `outputs/gsb_v2_centroid/official_evaluation.json` |
| Source version for an uncommitted run | `outputs/gsb_v2_centroid/source_commit.txt`, `outputs/gsb_v2_centroid/worktree.patch` |

The June development evaluation window is `[2021-06-01, 2021-07-01)`.
The GSB window is `[2021-09-01, 2021-10-31)`. The preparation receipt records
the eight shared IDs as an aggregate count and all 433 official IDs are ranked
in `users.txt` order. Only strictly pre-cutoff events contribute to the centroid.

## Earlier 500-user FKN reproduction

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
