"""Editable source for the Team Dynasty GSB v2 review PDF. Renders saved evidence only."""

import json
import subprocess
from hashlib import sha256
from html import escape
from pathlib import Path
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DESTINATION = HERE / 'dynasty_gsb_v2_paper_pre_review.pdf'
BUNDLE = HERE / 'dynasty_gsb_v2_reproducibility'
COURSE_EVIDENCE = 'evidence/course_gsb_v2'
TEAM_EVIDENCE = 'evidence/team'
DECODING_EVIDENCE = 'evidence/decoding_ablation'
HANDOFF = 'outputs/gsb_v2_handoff'
OFFICIAL = 'outputs/gsb_v2_catboost'
TRAINING = 'outputs/repeat_buy_catboost'
SELECTION = 'outputs/gsb_style_development'
RANKING = 'outputs/gsb_v2_centroid'
PACKAGE = '../work/gsb-final-planning/gsb/FAR_Trans_GSB_Final_433_v2'
PACKAGE_ARCHIVE = '../work/gsb-final-planning/FAR_Trans_GSB_Final_433_v2.zip'
PREDEFENCE = '../work/gsb-final-planning/dynasty/dynasty/dynasty_fkn_final_paper.pdf'
REVIEW_LOG = '../work/gsb-final-planning/dynasty-far-trans-dev-reproducibility-check (2).json'
HW9 = '../recsys-session3/outputs/hw9'
TITLE = 'Grounded User Profiles and Count-Weighted Retrieval on FAR-Trans'
AUTHORS = 'Anastasia Zaporozhets, Pavel Manuilov, Vladimir Kuznetsov'
INK = colors.HexColor('#172635')
MUTED = colors.HexColor('#415465')
ACCENT = colors.HexColor('#176965')
LINE = colors.HexColor('#cbd7dc')
SOFT = colors.HexColor('#edf4f5')
MARGIN = 52
WIDTH = A4[0] - 2 * MARGIN
COURSE_METHODS = (
    ('Latest Buy', 'latest_buy'), ('Latest Buy or Sell', 'latest_buy_or_sell'),
    ('Popularity', 'popularity'), ('Content-based filtering (CBF)', 'cbf'),
    ('Qwen3-1.7B asset Encoder', 'llmrec_encoder'), ('Original-text Encoder control', 'original_text_cbf'),
)
REPLAY_SOURCES = ('run_submission_catboost.py', 'run_repeat_buy_catboost.py', 'GSB_V2_CATBOOST_FREEZE.json',
                  'project/far-trans/starter.py')
PINNED_EVIDENCE = {
    f'{TEAM_EVIDENCE}/session2_settings.md': ('b3db24130c4061e8b07907d7b0db473106e268a9',
                                               'experiments/session2/README.md'),
    f'{DECODING_EVIDENCE}/user_profile_encoder.py': ('e089f811983411bb15b7c22099d701ee5a099cc7',
                                                      'project/far-trans-llm/user_profile_encoder.py'),
    f'{TEAM_EVIDENCE}/qwen_433_method_freeze.md': ('7a614a7863364e3627097b8ddd6b085973411f3a',
                                                   'final_433/METHOD_FREEZE.md'),
}


def load(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def verified(condition, description):
    if not condition:
        raise ValueError(f'Paper evidence mismatch: {description}')


def read_evidence():
    manifest = load(f'{OFFICIAL}/manifest.json')
    result = load(f'{OFFICIAL}/official_evaluation.json')
    baseline = load(f'{RANKING}/latest_buy_evaluation.json')
    selection = load(f'{SELECTION}/metrics.json')
    training = load(f'{TRAINING}/run_config.json')
    fit = load(f'{TRAINING}/metrics.json')
    freeze = load('GSB_V2_CATBOOST_FREEZE.json')
    protocol = load(f'{PACKAGE}/protocol.json')
    receipt = load(f'{RANKING}/ranking_protocol_receipt.json')
    references = load(f'{PACKAGE}/reference_metrics/result.json')
    qwen = load(f'{HANDOFF}/qwen_matched_development_metrics.json')
    unconstrained = load(f'{HW9}/profile_full_unconstrained/metrics.json')
    constrained = load(f'{HW9}/profile_full_constrained/metrics.json')
    for filename in ('predictions.csv', 'manifest.json', 'official_evaluation.json'):
        verified(digest(f'{OFFICIAL}/{filename}') == digest(f'{HANDOFF}/{filename}'), filename)
    verified(digest(f'{HANDOFF}/predictions.csv') == manifest['predictions_sha256'] == result['predictions_sha256'],
             'official prediction digest')
    verified(digest(f'{PACKAGE}/protocol.json') == result['protocol_sha256'] == baseline['protocol_sha256'],
             'shared official protocol')
    verified(digest(PACKAGE_ARCHIVE) == receipt['archive_sha256'], 'official archive digest')
    with ZipFile(ROOT / PACKAGE_ARCHIVE) as archive:
        for filename in ('GSB_Final_Evaluation_Instructions.md', 'protocol.json', 'reference_metrics/result.json'):
            verified(archive.read(f'{Path(PACKAGE).name}/{filename}') == (ROOT / PACKAGE / filename).read_bytes(), filename)
    verified(references['protocol_sha256'] == result['protocol_sha256']
             and references['users_sha256'] == protocol['users_sha256']
             and references['protocol_id'] == protocol['protocol_id'], 'course reference cohort and protocol')
    verified(set(references['metrics']) == {key for _, key in COURSE_METHODS}
             and all(row['users'] == protocol['users'] for row in references['metrics'].values()),
             'six course reference methods on 433 users')
    verified(references['metrics']['latest_buy'] == baseline['metrics']
             and references['prediction_sha256'] == baseline['predictions_sha256'], 'Latest Buy reference parity')
    for name, file in freeze['inputs'].items():
        verified(digest(file['path']) == manifest['inputs'][name]['sha256'], name)
    verified(digest('GSB_V2_CATBOOST_FREEZE.json') == manifest['freeze']['sha256'], 'method freeze')
    for path, key in zip((REPLAY_SOURCES[0], REPLAY_SOURCES[1], REPLAY_SOURCES[3]),
                         ('generator', 'catboost_experiment', 'starter'), strict=True):
        verified(digest(path) == manifest['code_sha256'][key], path)
    verified(digest(f'{HANDOFF}/qwen_matched_development_metrics.json')
             == '752f45ee42dbf5a9d6f985d604f5a06b9f94f021709436d18a9455035aeeeca5', 'matched Qwen metrics')
    verified(digest(f'{HW9}/profile_full_unconstrained/protocol.json')
             == digest(f'{HW9}/profile_full_constrained/protocol.json'), 'decoding ablation cohort')
    verified(unconstrained['response_source'] == constrained['response_source'], 'decoding ablation checkpoint')
    return manifest, result, baseline, selection, training, fit, protocol, receipt, qwen, unconstrained, constrained, references


def fonts():
    folder = Path('C:/Windows/Fonts')
    files = {'Serif': 'georgia.ttf', 'SerifBold': 'georgiab.ttf', 'SerifItalic': 'georgiai.ttf',
             'SerifBoldItalic': 'georgiaz.ttf', 'Sans': 'segoeui.ttf', 'SansBold': 'segoeuib.ttf',
             'Mono': 'consola.ttf'}
    if not all((folder / name).exists() for name in files.values()):
        return 'Times-Roman', 'Times-Bold', 'Helvetica', 'Helvetica-Bold', 'Courier'
    for key, name in files.items():
        pdfmetrics.registerFont(TTFont(key, str(folder / name)))
    pdfmetrics.registerFontFamily('Serif', normal='Serif', bold='SerifBold', italic='SerifItalic',
                                  boldItalic='SerifBoldItalic')
    pdfmetrics.registerFontFamily('Sans', normal='Sans', bold='SansBold', italic='Sans', boldItalic='SansBold')
    return 'Serif', 'SerifBold', 'Sans', 'SansBold', 'Mono'


SERIF, SERIF_BOLD, SANS, SANS_BOLD, MONO = fonts()
STYLES = {
    'title': ParagraphStyle('Title', fontName=SERIF_BOLD, fontSize=28, leading=33, textColor=INK, spaceAfter=12),
    'authors': ParagraphStyle('Authors', fontName=SANS_BOLD, fontSize=11.2, leading=15, textColor=INK, spaceAfter=3),
    'affiliation': ParagraphStyle('Affiliation', fontName=SANS, fontSize=9.6, leading=13,
                                  textColor=MUTED, spaceAfter=14),
    'section': ParagraphStyle('Section', fontName=SERIF_BOLD, fontSize=16, leading=21, textColor=INK,
                              spaceBefore=12, spaceAfter=7, keepWithNext=True),
    'subsection': ParagraphStyle('Subsection', fontName=SANS_BOLD, fontSize=10.6, leading=14, textColor=ACCENT,
                                 spaceBefore=9, spaceAfter=4, keepWithNext=True),
    'body': ParagraphStyle('Body', fontName=SERIF, fontSize=10.35, leading=15.1, textColor=INK, spaceAfter=8),
    'small': ParagraphStyle('Small', fontName=SANS, fontSize=8.6, leading=12, textColor=MUTED, spaceAfter=5),
    'caption': ParagraphStyle('Caption', fontName=SANS, fontSize=8.75, leading=12, textColor=MUTED,
                              spaceBefore=5, spaceAfter=10),
    'abstract': ParagraphStyle('Abstract', fontName=SERIF, fontSize=10.5, leading=15.6, textColor=INK),
    'reference': ParagraphStyle('Reference', fontName=SANS, fontSize=8.3, leading=11.6, textColor=INK,
                                 leftIndent=15, firstLineIndent=-15, spaceAfter=2.8),
    'code': ParagraphStyle('Code', fontName=MONO, fontSize=8.45, leading=11.6, textColor=INK),
}


def p(text, style='body'):
    return Paragraph(text, STYLES[style])


def link(label, target):
    uri = target if target.startswith('https://') else quote(f'{BUNDLE.name}/{target}', safe='/.-_')
    return f'<link href="{escape(uri, quote=True)}" color="#176965">{escape(label)}</link>'


def panel(flowable):
    return Table([[flowable]], colWidths=[WIDTH], style=TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), SOFT), ('LINEBEFORE', (0, 0), (0, -1), 2, ACCENT),
        ('LEFTPADDING', (0, 0), (-1, -1), 12), ('RIGHTPADDING', (0, 0), (-1, -1), 12),
        ('TOPPADDING', (0, 0), (-1, -1), 9), ('BOTTOMPADDING', (0, 0), (-1, -1), 9),
    ]))


def table(headers, rows, col_widths, *, emphasis=None, padding=6.5, left_columns=(0,)):
    cells = []
    for r, values in enumerate([headers, *rows]):
        row = []
        for c, value in enumerate(values):
            style = ParagraphStyle('Table cell', fontName=SANS_BOLD if r in (0, emphasis) else SANS,
                                   fontSize=9.1, leading=12, textColor=colors.white if r == 0 else INK,
                                   alignment=TA_LEFT if c in left_columns else TA_RIGHT)
            row.append(Paragraph(escape(str(value)), style))
        cells.append(row)
    rules = [
        ('BACKGROUND', (0, 0), (-1, 0), INK), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 9), ('RIGHTPADDING', (0, 0), (-1, -1), 9),
        ('TOPPADDING', (0, 0), (-1, -1), padding), ('BOTTOMPADDING', (0, 0), (-1, -1), padding),
        ('LINEBELOW', (0, 1), (-1, -1), 0.45, LINE),
    ]
    if emphasis is not None:
        rules.append(('BACKGROUND', (0, emphasis), (-1, emphasis), SOFT))
    return Table(cells, colWidths=col_widths, repeatRows=1, style=TableStyle(rules))


def page_chrome(canvas, doc):
    width, height = A4
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.line(MARGIN, height - 49, width - MARGIN, height - 49)
    canvas.line(MARGIN, 43, width - MARGIN, 43)
    canvas.setFillColor(ACCENT)
    canvas.setFont(SANS_BOLD, 9.5)
    canvas.drawString(MARGIN, height - 37, 'TEAM DYNASTY')
    canvas.setFillColor(MUTED)
    canvas.setFont(SANS, 8.7)
    canvas.drawRightString(width - MARGIN, height - 37, 'LLM4Rec  /  GSB v2  /  Review draft')
    canvas.drawString(MARGIN, 28, 'FAR-Trans')
    canvas.drawRightString(width - MARGIN, 28, str(doc.page))
    canvas.restoreState()


def june_audit_excerpt():
    messages = load(REVIEW_LOG)['messages']
    mechanical = json.dumps(messages[33], ensure_ascii=False)
    failure = json.dumps(messages[41], ensure_ascii=False)
    review = json.dumps(messages[48], ensure_ascii=False)
    quote_text = 'Both are available in the AEDAK market.'
    for token in ('0.031966261207060455', '0.2906023746096405', 'mechanically_valid_pending_human'):
        verified(token in mechanical, 'saved June mechanical diagnostic')
    verified(quote_text in failure and 'do not establish purchase availability' in failure, 'grounding failure U001')
    for token in ("'human_unsupported': 46", "'human_supported': 45", "'automatic_template_fallback': 9"):
        verified(token in review, 'saved June review outcomes')
    return {
        'provenance': {'source': Path(REVIEW_LOG).name, 'source_sha256': digest(REVIEW_LOG),
                       'message_indices_zero_based': {'mechanical': 33, 'failure_example': 41, 'review_counts': 48},
                       'scope': 'Selected fields transcribed from the saved regeneration and review export'},
        'june_development_users': 100, 'users_with_eligible_buys': 11,
        'mechanical_only_ndcg_at_10': 0.031966261207060455,
        'mechanical_only_ndcg_at_10_nonempty': 0.2906023746096405,
        'mechanical_template_fallbacks': 9, 'human_grounding_template_fallbacks': 46,
        'human_review_retained_profiles': 45, 'total_template_fallbacks': 55,
        'failure_example': {'anonymous_profile': 'U001', 'generated_claim': quote_text,
                            'recorded_reason': 'Both records list the AEDAK market code. The supplied records do not establish purchase availability.',
                            'review_outcome': 'unsupported, use the template'},
    }


def write_bundle(manifest, receipt):
    sources = {path: path for path in REPLAY_SOURCES}
    sources.update({entry['path']: entry['path'] for entry in load('GSB_V2_CATBOOST_FREEZE.json')['inputs'].values()})
    sources.update({f'{OFFICIAL}/{name}': f'{OFFICIAL}/{name}'
                    for name in ('predictions.csv', 'manifest.json', 'official_evaluation.json')})
    for path in (f'{RANKING}/latest_buy_evaluation.json', f'{HANDOFF}/qwen_matched_development_metrics.json'):
        sources[path] = path
    for name in ('GSB_Final_Evaluation_Instructions.md', 'protocol.json', 'reference_metrics/result.json'):
        sources[f'{COURSE_EVIDENCE}/{name}'] = f'{PACKAGE}/{name}'
    sources[f'{TEAM_EVIDENCE}/pre_defence_paper.pdf'] = PREDEFENCE
    sources[f'{DECODING_EVIDENCE}/unconstrained_metrics.json'] = f'{HW9}/profile_full_unconstrained/metrics.json'
    sources[f'{DECODING_EVIDENCE}/constrained_metrics.json'] = f'{HW9}/profile_full_constrained/metrics.json'
    bundled = {target: (ROOT / source).read_bytes() for target, source in sources.items()}
    for name, (commit, path) in PINNED_EVIDENCE.items():
        bundled[name] = subprocess.check_output(['git', 'show', f'{commit}:{path}'], cwd=ROOT)
    bundled['evidence/pinned_source_versions.txt'] = ''.join(
        f'{name}  {commit}:{path}\n' for name, (commit, path) in PINNED_EVIDENCE.items()).encode()
    bundled[f'{TEAM_EVIDENCE}/june_prose_audit_excerpt.json'] = (json.dumps(june_audit_excerpt(), indent=2) + '\n').encode()
    bundled['REPLAY.txt'] = f'''Team Dynasty GSB v2 reproducibility bundle

Review
Extract the entire ZIP and open {DESTINATION.name} beside the
{BUNDLE.name}/ folder. PDF evidence links follow this layout.
If the viewer blocks local links, use the paths below from this folder.

Official submission evidence
  {OFFICIAL}/predictions.csv
  {OFFICIAL}/official_evaluation.json
  {OFFICIAL}/manifest.json
The predictions and original run manifest are byte-for-byte copies.
The original manifest records the paths and command from the historical checkout.
Predictions SHA-256: {manifest['predictions_sha256']}
Model SHA-256: {manifest['inputs']['model']['sha256']}
SHA256SUMS.txt lists the bundled evidence and source hashes.

Frozen-model replay in a Git checkout
Use the team repository at the final commit once recorded. The original manifest
records base {manifest['source_version']['commit']} with a dirty working tree.
Restore the following exact source and freeze files at checkout-relative paths:
  run_submission_catboost.py
  run_repeat_buy_catboost.py
  GSB_V2_CATBOOST_FREEZE.json
  project/far-trans/starter.py
Commit the first three files. The matching course starter is already tracked.
To retain the development selection and protocol preparation history, also commit
run_gsb_style_development.py, run_recency_centroid_development.py,
prepare_fkn_ranking_inputs.py, and run_submission_centroid.py.
Commit output/pdf/dynasty_gsb_v2_paper.py to retain the editable paper source.

Restore the following Git-ignored inputs at checkout-relative paths:
  {TRAINING}/model.cbm
  {TRAINING}/run_config.json
  {SELECTION}/run_config.json
  {SELECTION}/metrics.json
  {RANKING}/ranking_protocol.json
  {RANKING}/ranking_protocol_receipt.json

Supply the four FAR-Trans CSVs separately in one directory:
  asset_information.csv
  close_prices.csv
  customer_information.csv
  transactions.csv
The expected data hashes are in the original manifest and ranking receipt.
For scoring, use the separately supplied FAR_Trans_GSB_Final_433_v2.zip:
  SHA-256: {receipt['archive_sha256']}
  Extract it and retain fkn_final_evaluate.py, protocol.json, users.txt,
  and far_trans_starter/ together in the package directory.
  The included course evidence copies document the protocol and reference results.

Replay commands for PowerShell, from the Git checkout root
Use the recorded Python 3.12.7 and CatBoost 1.2.8 environment. Set $data to the
FAR-Trans CSV directory, $package to the extracted official package, and $out
to a fresh replay directory. Verify the generated digest before scoring.

  & 'C:\\Anaconda\\python.exe' -B .\\run_submission_catboost.py `
      --data $data --output $out
  (Get-FileHash -Algorithm SHA256 (Join-Path $out 'predictions.csv')).Hash
  $evaluator = Join-Path $package 'fkn_final_evaluate.py'
  & 'C:\\Anaconda\\python.exe' -B $evaluator --data-dir $data `
      --predictions (Join-Path $out 'predictions.csv')

Final commit SHA: pending.
PaperReview.ai link: pending.
'''.encode()
    bundled['SHA256SUMS.txt'] = ''.join(f'{sha256(data).hexdigest()}  {path}\n'
                                       for path, data in sorted(bundled.items())).encode()
    for name, data in bundled.items():
        target = BUNDLE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    with ZipFile(BUNDLE.with_suffix('.zip'), 'w', compression=ZIP_DEFLATED) as archive:
        archive.write(DESTINATION, DESTINATION.name)
        for name, data in sorted(bundled.items()):
            archive.writestr(f'{BUNDLE.name}/{name}', data)


def build():
    (manifest, result, baseline, selection, training, fit, protocol, receipt, qwen, unconstrained,
     constrained, references) = read_evidence()
    reviewed = qwen['llm_profile_query_tfidf_human_reviewed_seed42']
    template = qwen['template_query_tfidf']
    centroid = qwen['original_text_cbf_7fields']
    qwen_gain = reviewed['ndcg_at_10'] - template['ndcg_at_10']
    official_gain = result['metrics']['ndcg_at_10'] - baseline['metrics']['ndcg_at_10']
    june_rows = [
        ('Deterministic matched template', f"{template['ndcg_at_10']:.6f}", f"{template['ndcg_at_10_nonempty']:.6f}"),
        ('Qwen prose · mechanical checks only', '0.031966', '0.290602'),
        ('Qwen prose · mechanical and human review', f"{reviewed['ndcg_at_10']:.6f}",
         f"{reviewed['ndcg_at_10_nonempty']:.6f}"),
        ('Count-weighted seven-field centroid', f"{centroid['ndcg_at_10']:.6f}", f"{centroid['ndcg_at_10_nonempty']:.6f}"),
    ]
    methods = [('Latest Buy', 'latest_buy'), ('0.75 Latest Buy / centroid blend', 'rrf_latest_buy_w0.75'),
               ('CatBoost repeat-buy reranker', 'catboost_ranker')]
    primary = selection['primary_metric']
    selection_rows = [(name, *(f"{window['methods'][key]['ndcg_at_10']:.6f}" for window in selection['windows']),
                       f"{selection['method_means'][key][primary]:.6f}") for name, key in methods]
    official_rows = [('CatBoost repeat-buy reranker', 'Team submission', str(result['metrics']['ndcg_at_10']))]
    official_rows += [(name, 'Course reference', str(references['metrics'][key]['ndcg_at_10']))
                      for name, key in COURSE_METHODS]
    counts = manifest['popularity_fill']
    qwen_data = link('matched metrics', f'{HANDOFF}/qwen_matched_development_metrics.json')
    catboost_data = link('official evaluator JSON', f'{OFFICIAL}/official_evaluation.json')
    baseline_data = link('Latest Buy evaluator JSON', f'{RANKING}/latest_buy_evaluation.json')
    reference_data = link('course reference results', f'{COURSE_EVIDENCE}/reference_metrics/result.json')
    story = [
        p(TITLE, 'title'),
        p(AUTHORS, 'authors'),
        p('Team Dynasty · HSE University · LLM4Rec final project · December 2026', 'affiliation'),
        panel(p('<b>Abstract.</b> We test whether replacing a count-preserving purchase-history template with zero-shot '
                f'Qwen prose improves a fixed TF-IDF retriever on FAR-Trans. Across {reviewed["users"]} June development '
                f'users, human-reviewed Qwen scored {reviewed["ndcg_at_10"]:.6f} nDCG@10, compared with '
                f'{template["ndcg_at_10"]:.6f} for the matched template and {centroid["ndcg_at_10"]:.6f} for a '
                'count-weighted centroid. The reviewed Qwen pipeline used the template for 55 profiles. For the official '
                'GSB v2 benchmark we froze a CatBoost repeat-buy reranker after comparing three methods on two 60-day '
                f'development windows. It scored {result["metrics"]["ndcg_at_10"]:.6f} on {protocol["users"]} users, '
                f'compared with {baseline["metrics"]["ndcg_at_10"]:.6f} for course Latest Buy.', 'abstract')),
        p('1. Research question', 'section'),
        p('Does a zero-shot summary improve top-10 purchase retrieval over a deterministic rendering of the same '
          'pre-cutoff Buy history, and how much of that gain survives a grounding check? Ramos et al. [1] use language '
          'profiles to make recommendations easier to inspect. We test profile wording and compression in a fixed '
          'sparse retriever using observed purchases from FAR-Trans [2]. The course Encoder paraphrases item metadata [3]. '
          'Our matched intervention changes the user query.'),
        p('2. Matched June development experiment', 'section'),
        p('<b>Protocol.</b> The course starter selected 100 warm users in its deterministic seed-42 hash order. Each had '
          'a pre-cutoff profile and eligible Buy history. The 767 eligible assets had as-of metadata and a positive '
          'pre-cutoff close. Relevance was binary for distinct eligible Buy ISINs in [2021-06-01, 2021-07-01). '
          'Repeats could be relevant. The primary mean includes all 100 users, assigning zero to the 89 with empty truth. '
          'We also report the mean among the 11 users with eligible future Buys.'),
        p('<b>Matched control and treatment.</b> The template renders each history entry once per Buy event. Qwen receives '
          'the same records with explicit counts and generates up to 160 words. The corpus uses seven original fields: '
          'asset name, short name, category, subcategory, sector, industry, and market ID. Both arms share the corpus '
          'and smoothed TF-IDF vocabulary, L2 normalization, cosine scoring over all eligible assets, and ascending ISIN '
          'tie-breaking. The treatment can change wording, emphasis, and which details appear.'),
        p('<b>Centroid comparator.</b> The centroid sums the normalized asset vectors weighted by historical Buy-event '
          'counts, then normalizes the sum and uses the same cosine scorer. A zero score vector falls back to pre-cutoff '
          'popularity. The centroid provides a development comparison with direct count weighting.'),
        PageBreak(),
        p('3. June development results and grounding', 'section'),
        p('The original cache was unavailable. The archived rerun generated all 100 seed-42 count-emphasis responses with '
          'Qwen3-1.7B [4] on Apple MPS FP16, thinking off, temperature 0.7, top-p 0.8, top-k 20, and a 256-token cap. '
          'The two Qwen rows use the same generated texts. The mechanical-only row is a pre-review diagnostic.'),
        table(('Method', 'All 100 users', '11 with eligible Buys'), june_rows, [302, 81, WIDTH - 383], emphasis=3),
        p(f'<b>Table 1.</b> Binary nDCG@10 on June development. Reviewed rows come from the verified {qwen_data}. '
          f'The {link("June audit excerpt", f"{TEAM_EVIDENCE}/june_prose_audit_excerpt.json")} records the diagnostic and grounding counts.', 'caption'),
        p('Human grounding review', 'subsection'),
        p('Mechanical checks rejected nine profiles for token or word caps or multiline output. Vladimir Kuznetsov reviewed '
          'the remaining 91 against their source Buy records with rankings, future labels, and scores withheld. The review '
          'retained 45 profiles and rejected 46 for unsupported claims. The 9 mechanical and 46 grounding rejections '
          'produced 55 template fallbacks.'),
        panel(p('<b>Failure case U001.</b> Two source entries carried the market code AEDAK. Qwen wrote, '
                '<i>“Both are available in the AEDAK market.”</i> The reviewer found that the metadata supplied a code '
                'without evidence of purchase availability and routed the profile to the template.', 'abstract')),
        p('Effect on retrieval', 'subsection'),
        p(f'Grounding review lowered the all-user mean by 0.005000 on the same generated texts. Reviewed Qwen scored '
          f'{qwen_gain:+.6f} above the matched template, while the centroid led the reviewed alternatives. The Qwen '
          'advantage is an observed difference for one seed and a cohort with only 11 labelled users. One reviewer '
          'made the grounding judgments, so inter-reviewer agreement is unknown.'),
        p('Verified decoding ablation', 'subsection'),
        p('A separate June weighted-profile study [6] held the checkpoint, prompts, protocol, validator, fallback, and '
          'ranker fixed and added a decoding-time JSON constraint. Valid outputs rose from '
          f'{unconstrained["profiles_passed_validation"]}/100 to {constrained["profiles_passed_validation"]}/100. '
          f'All-user nDCG@10 moved from {unconstrained["methods"]["llm_profile"]["ndcg_at_10"]:.6f} to '
          f'{constrained["methods"]["llm_profile"]["ndcg_at_10"]:.6f}. Its frequency-template control scored '
          f'{constrained["methods"]["template"]["ndcg_at_10"]:.6f} in both runs. This ablation concerns weighted '
          'feature profiles, a distinct representation from the prose comparison.'),
        p('Evidence on the official cohort', 'subsection'),
        p('The saved 433-user branch documents a Qwen tag-profile runner and its matched template [7]. The available '
          'evidence lacks the matched 433-user prediction files and evaluator outputs. Table 1 reports June development. '
          'The course asset Encoder and its original-text control in Table 3 are item-side references.'),
        PageBreak(),
        p('4. CatBoost selection and official GSB v2 evaluation', 'section'),
        p('<b>Reranker.</b> CatBoost 1.2.8 [5] reranks the course’s top 30 Latest Buy candidates, including popularity fill. '
          'The generator checks that their first ten reproduce course Latest Buy. Seven features use strictly pre-cutoff '
          'events. They encode baseline rank, days since the last and previous Buys, Buy counts over 30 days, 90 days and '
          'all history, and a flag for a Sell on a later date than the last Buy. Missing Buy ages use -1 and missing counts use zero. '
          'Tied predictions preserve Latest Buy order.'),
        p(f'<b>Training.</b> The saved CPU model used PairLogit with {training["model_params"]["iterations"]} trees, depth '
          f'{training["model_params"]["depth"]}, learning rate {training["model_params"]["learning_rate"]}, and seed '
          f'{training["model_params"]["random_seed"]}. The February, March, and April 2021 snapshots supplied 1,500 warm '
          f'users each and {fit["training"]["rows"]:,} candidate rows. Each cutoff/user pair formed a ranking group. '
          'Its targets were distinct eligible Buys in that snapshot’s ensuing calendar month.'),
        p('<b>60-day development selection.</b> The May 1 and July 1 windows required an eligible Buy in the previous '
          'three calendar months and at least three distinct eligible Buy labels within the scoring window. All qualifying '
          'users were scored by each method. Labels defined cohort membership and relevance. Features and candidates used '
          'pre-cutoff inputs. The frozen blend combined the Latest Buy and centroid top tens using weighted reciprocal '
          'rank with offset 10 and a Latest Buy weight of 0.75.'),
        table(('Method', 'May 1 · 567', 'July 1 · 397', 'Equal-weight mean'), selection_rows,
              [226, 79, 79, WIDTH - 384], emphasis=3, padding=4),
        p(f'<b>Table 2.</b> Development nDCG@10 for [2021-05-01, 2021-06-30) and [2021-07-01, 2021-08-30). '
          f'These periods had been used in prior experiments. The predeclared equal-weight mean selected CatBoost. '
          f'It beat Latest Buy in both windows. {link("Saved selection metrics", f"{SELECTION}/metrics.json")} · '
          f'{link("Freeze record", "GSB_V2_CATBOOST_FREEZE.json")}', 'caption'),
        p('<b>Official cohort.</b> The GSB v2 release [3] uses 433 warm users and 785 assets with as-of metadata and a '
          'positive pre-cutoff close. The cutoff is 2021-09-01 and the scoring window is [2021-09-01, 2021-10-31). '
          'Each official user had an eligible Buy from June 1 through August 31 and at least three distinct eligible Buy '
          'labels in the scoring window. Repeat Buys count. The evaluator filters '
          f'exact duplicates and negative transaction IDs. {receipt["development_overlap"]} users also appeared in the June '
          'development cohort. Its label window ended before the official window began.'),
        table(('Official method', 'Source', 'nDCG@10 · all 433'), official_rows,
              [WIDTH - 241, 104, 137], emphasis=1, padding=3, left_columns=(0, 1)),
        p(f'<b>Table 3.</b> CatBoost and six packaged course references on the same official GSB v2 protocol. '
          f'CatBoost gained {official_gain:+.6f} nDCG@10 over Latest Buy. {catboost_data} · {reference_data} · '
          f'{baseline_data}', 'caption'),
        p(f'Popularity fill supplied {counts["candidate_slots"]:,} candidate slots across '
          f'{counts["users_with_candidate_fill"]} users and {counts["prediction_rows_from_fill"]} final rows across '
          f'{counts["users_with_fill_in_predictions"]} users. There were {manifest["prediction_fallbacks"]} model-score '
          'fallbacks. The metric measures purchase retrieval.', 'small'),
        PageBreak(),
        p('5. Reproducibility and contributions', 'section'),
        p(f'<b>Official evidence.</b> {link("Exact evaluated predictions.csv", f"{OFFICIAL}/predictions.csv")} '
          f'({manifest["prediction_rows"]:,} data rows) · {catboost_data} · '
          f'{link("original run manifest", f"{OFFICIAL}/manifest.json")} · {link("saved model.cbm", f"{TRAINING}/model.cbm")}. '
          'The manifest and evaluator record the same CSV digest.'),
        panel(p(f'<b>Predictions SHA-256</b><br/><font name="{MONO}">{manifest["predictions_sha256"]}</font><br/>'
                f'<b>Model SHA-256</b><br/><font name="{MONO}">{manifest["inputs"]["model"]["sha256"]}</font>',
                'small')),
        p('Independent replay', 'subsection'),
        p(f'Extract <b>{BUNDLE.name}.zip</b> and keep this PDF beside its evidence folder. The '
          f'{link("replay guide", "REPLAY.txt")} lists the exact paths and the source files to commit. Use a Git checkout '
          'with the bundled generator, feature code, freeze record, and tracked course starter.'),
        p(f'<b>Required saved inputs.</b> Under <b>{TRAINING}/</b>, '
          f'{link("model.cbm", f"{TRAINING}/model.cbm")} and {link("run_config.json", f"{TRAINING}/run_config.json")}. '
          f'Under <b>{SELECTION}/</b>, {link("run_config.json", f"{SELECTION}/run_config.json")} and '
          f'{link("metrics.json", f"{SELECTION}/metrics.json")}. Under <b>{RANKING}/</b>, '
          f'{link("ranking_protocol.json", f"{RANKING}/ranking_protocol.json")} and '
          f'{link("ranking_protocol_receipt.json", f"{RANKING}/ranking_protocol_receipt.json")}.', 'small'),
        p('Use Anaconda Python 3.12.7 and CatBoost 1.2.8. In PowerShell, set <b>$data</b> to the separately supplied FAR-Trans CSV directory, '
          '<b>$package</b> to the extracted GSB v2 directory, and <b>$out</b> to a fresh replay directory. Verify the replay '
          'CSV against the recorded digest before scoring.', 'small'),
        panel(Preformatted(
            "& 'C:\\Anaconda\\python.exe' -B .\\run_submission_catboost.py `\n"
            '  --data $data --output $out\n'
            "$evaluator = Join-Path $package 'fkn_final_evaluate.py'\n"
            "& 'C:\\Anaconda\\python.exe' -B $evaluator --data-dir $data `\n"
            '  --predictions (Join-Path $out \'predictions.csv\')', STYLES['code'])),
        Spacer(1, 5),
        p(f'<b>Source version.</b> The original manifest identifies dirty-worktree base '
          f'<font name="{MONO}">{manifest["source_version"]["commit"]}</font> and records the working source hashes. '
          '<b>Final commit SHA:</b> pending. <b>PaperReview.ai link:</b> pending.', 'small'),
        p('Team contributions and personal verification', 'subsection'),
        p('<b>Anastasia Zaporozhets</b> designed the matched prose/template test, implemented the centroid, and studied '
          'count emphasis. <b>Pavel Manuilov</b> implemented the decoding constraint and assembled the GSB v2 reranker '
          'submission with Codex assistance. <b>Vladimir Kuznetsov</b> ran the tag requirement study and performed the '
          'human grounding review.', 'small'),
        p('Pavel hand-checked position 30 in the separate decoding experiment. After reducing three Buy rows to two '
          'distinct targets, he computed nDCG@10 of 0.613147 for a rank-one hit and 0.564092 for hits at ranks two and '
          f'ten. Both match the saved per-user scores [6]. Vladimir also documented a position-30 hand calculation for '
          f'the distinct tag ablation in the {link("pre-defence paper", f"{TEAM_EVIDENCE}/pre_defence_paper.pdf")}. OpenCode and Codex assisted '
          'implementation, checks, and drafting. The grounding decisions were made by the human reviewer.', 'small'),
        p('References and evidence', 'subsection'),
        p(f'[1] Ramos et al. {link("Transparent and Scrutable Recommendations Using Natural Language User Profiles", "https://aclanthology.org/2024.acl-long.753/")}. ACL, 2024.', 'reference'),
        p(f'[2] Sanz-Cruzado, Droukas, and McCreadie. FAR-Trans, 2024. '
          f'{link("Paper", "https://arxiv.org/abs/2407.08692")} · {link("University of Glasgow dataset", "https://researchdata.gla.ac.uk/1658/")}.', 'reference'),
        p(f'[3] LLM4Rec course staff. {link("GSB Final Evaluation Instructions", f"{COURSE_EVIDENCE}/GSB_Final_Evaluation_Instructions.md")} · '
          f'{link("GSB v2 protocol", f"{COURSE_EVIDENCE}/protocol.json")} · {reference_data}.', 'reference'),
        p(f'[4] Qwen Team. {link("Qwen3-1.7B pinned checkpoint", "https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")} · '
          f'{link("Team Session 2 settings", f"{TEAM_EVIDENCE}/session2_settings.md")}.', 'reference'),
        p(f'[5] Prokhorenkova et al. {link("CatBoost: unbiased boosting with categorical features", "https://papers.nips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html")}. NeurIPS, 2018.', 'reference'),
        p(f'[6] Manuilov. Constrained Qwen User Profiles for FAR-Trans. '
          f'{link("Experiment code", f"{DECODING_EVIDENCE}/user_profile_encoder.py")} · '
          f'{link("Unconstrained metrics", f"{DECODING_EVIDENCE}/unconstrained_metrics.json")} · '
          f'{link("Constrained metrics", f"{DECODING_EVIDENCE}/constrained_metrics.json")}.', 'reference'),
        p(f'[7] Dynasty. {link("433-user Qwen tag-selector method freeze", f"{TEAM_EVIDENCE}/qwen_433_method_freeze.md")}.', 'reference'),
    ]
    doc = SimpleDocTemplate(str(DESTINATION), pagesize=A4, leftMargin=MARGIN - 6, rightMargin=MARGIN - 6,
                            topMargin=60, bottomMargin=52, title=TITLE, author=AUTHORS,
                            subject='Team Dynasty final paper for GSB v2 review')
    doc.build(story, onFirstPage=page_chrome, onLaterPages=page_chrome)
    write_bundle(manifest, receipt)


if __name__ == '__main__':
    build()
