/** Build the rubric revision from the existing deck, sealed evidence and spoken script. */
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawnSync } from 'node:child_process';

const args = process.argv.slice(2);
const option = (name, fallback) => args.includes(name) ? args[args.indexOf(name) + 1] : fallback;
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const runtime = option('--runtime-root', process.env.CODEX_PRIMARY_RUNTIME_ROOT);
if (!runtime) throw new Error('Pass --runtime-root pointing to the bundled dependencies directory.');
const { PresentationFile, FileBlob } = await import(pathToFileURL(path.join(runtime,
  'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const source = path.resolve(option('--source', path.join(ROOT, 'docs/course/deliverables/presentation-final.pptx')));
const output = path.resolve(option('--output', path.join(ROOT, 'outputs/course-materials/rubric-presentation-20261209/candidate.pptx')));
await fs.mkdir(path.dirname(output), { recursive: true });
try { await fs.access(output); throw new Error(`Output already exists: ${output}`); }
catch (error) { if (error.code !== 'ENOENT') throw error; }
const read = async name => JSON.parse(await fs.readFile(path.join(ROOT, name), 'utf8'));
const historical = await read('docs/experiments/round27/evidence/phase2-summary.json');
const blind = await read('docs/experiments/round27/evidence/phase2-blind-summary.json');
const timing = await read('docs/experiments/round27/evidence/phase2-timing-summary.json');
const scriptText = await fs.readFile(path.join(ROOT, 'docs/course/presentation.md'), 'utf8');
const spoken = [...scriptText.split('## Final spoken script')[1].split('## Q&A preparation')[0]
  .matchAll(/^> (.+)$/gm)].map(match => match[1]);
if (spoken.length !== 11) throw new Error('Expected exactly 11 spoken paragraphs.');
const deck = await PresentationFile.importPptx(await FileBlob.load(source));
if (![18, 19, 20, 21, 22].includes(deck.slides.items.length)) throw new Error('Source must have 11 main and 7 to 11 appendix slides.');
const slideCount = deck.slides.items.length;
const C = { navy: '#0f2537', teal: '#059669', blue: '#2563eb', red: '#dc2626',
  amber: '#b45309', muted: '#475569', light: '#f8fafc', border: '#cbd5e1' };
const font = 'Segoe UI';
const invis = { style: 'solid', fill: 'none', width: 0 };
const percent = value => `${(value * 100).toFixed(2)}%`;
const metric = (group, method, key) => group[method][key];
const H = historical.summary_table.corrupted_12_macro;
const B = blind.summary_table.blind_12_macro;
const T = timing.method_means;

function rect(slide, name, x, y, w, h, fill, border = 'none') {
  return slide.shapes.add({ name, geometry: 'rect', position: { left: x, top: y, width: w, height: h },
    fill, line: { style: 'solid', fill: border, width: border === 'none' ? 0 : 1 } });
}
function text(slide, name, value, x, y, w, h, size = 18, color = C.navy, bold = false, role) {
  const shape = slide.shapes.add({ name, geometry: 'textbox', position: { left: x, top: y, width: w, height: h },
    fill: 'none', line: invis, ...(role ? { placeholderType: role, placeholderIndex: role === 'title' ? 0 : 1 } : {}) });
  shape.text = value;
  shape.text.style = { typeface: font, fontSize: `${size}pt`, color, bold, insets: 0,
    verticalAlignment: 'top', wrap: true };
  return shape;
}
function header(slide, number, title, sourceLabel) {
  slide.background.fill = '#ffffff';
  rect(slide, 'Top accent', 0, 0, 1280, 7, C.teal);
  text(slide, 'Section', `ECE4450J  |  SELECTIVE IMAGE CLASSIFICATION`, 48, 22, 1140, 24, 10, C.teal, true);
  text(slide, 'Title', title, 48, 60, 1184, 78, 28, C.navy, true, 'title');
  text(slide, 'Source', sourceLabel, 48, 676, 1110, 26, 9.5, C.muted);
  text(slide, 'Slide number', `${number} / 11`, 1160, 676, 72, 26, 9.5, C.muted);
}
function panel(slide, name, title, body, x, y, w, h, accent = C.teal, size = 18) {
  rect(slide, `${name} background`, x, y, w, h, C.light, C.border);
  rect(slide, `${name} accent`, x, y, 5, h, accent);
  text(slide, `${name} heading`, title, x + 20, y + 16, w - 40, 66, 20, accent, true);
  text(slide, `${name} body`, body, x + 20, y + 90, w - 40, h - 106, size);
}
function table(slide, name, values, x, y, w, h, widths, highlight = -1) {
  const t = slide.tables.add({ rows: values.length, columns: values[0].length,
    left: x, top: y, width: w, height: h, columnWidths: widths, values });
  t.name = name;
  t.borders.assign({ style: 'solid', fill: C.border, width: 1 });
  for (let row = 0; row < values.length; row++) {
    t.rows[row].height = h / values.length;
    t.cells.block({ row, column: 0, rowCount: 1, columnCount: values[0].length }).assign({
      fill: row === 0 ? C.navy : row === highlight ? '#ecfdf5' : row % 2 ? '#ffffff' : '#f1f5f9',
      textStyle: { typeface: font, fontSize: '16pt', color: row === 0 ? '#ffffff' : C.navy,
        bold: row === 0 || row === highlight }, margins: { left: 10, right: 10, top: 8, bottom: 8 },
      anchor: 'center', horizontalOverflow: 'wrap' });
  }
  return t;
}
function bars(slide, name, categories, series, x, y, w, h, max, unit = '0.0') {
  const chart = slide.charts.add('bar', { position: { left: x, top: y, width: w, height: h },
    categories, series, hasLegend: series.length > 1, legend: { position: 'bottom', textStyle: { typeface: font, fontSize: '14pt' } },
    barOptions: { direction: 'column', grouping: 'clustered', gapWidth: 100 },
    xAxis: { textStyle: { typeface: font, fontSize: '15pt', color: C.muted } },
    yAxis: { minimumScale: 0, maximumScale: max, numberFormatCode: unit,
      textStyle: { typeface: font, fontSize: '13pt', color: C.muted },
      majorGridlines: { style: 'solid', fill: '#e2e8f0', width: 1 } },
    dataLabels: { showValue: true, position: 'outEnd', numberFormatCode: unit,
      textStyle: { typeface: font, fontSize: '14pt', color: C.navy } }, chartFill: '#ffffff', chartLine: invis });
  chart.name = name;
  return chart;
}
async function image(slide, name, filename, x, y, w, h, crop) {
  const bytes = await fs.readFile(path.join(ROOT, 'docs/course/assets', filename));
  slide.images.add({ name, blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    contentType: 'image/png', alt: name, fit: 'contain', ...(crop ? { crop } : {}),
    position: { left: x, top: y, width: w, height: h } });
}
const timings = ['0:00-0:25', '0:25-1:10', '1:10-1:45', '1:45-2:25', '2:25-3:10',
  '3:10-3:55', '3:55-4:40', '4:40-5:15', '5:15-5:45', '5:45-6:15', '6:15-6:40'];
const sourceNotes = [
  'Round 27 historical and confirmatory summaries; project question is Track B3.',
  'docs/course/final-report.md, Problem and data; round27/plan.md. risk@90 retains 9,000 of 10,000 views within each condition. Historical conditions informed development; confirmatory models and gates were frozen.',
  'round27/evidence/phase2-summary.json, corrupted_12_macro. All baseline numbers are five-seed means. SURE (arXiv:2403.00543), Eq. (1)-(5) and Appendix A; src/sure_training.py, RECIPE and sure_loss: CE + 0.5 RegMixup + 0.5 CRL. Beta(10,10), cosine scale 8, SAM rho 0.05, SWA start 120. The cropped architecture omits its simplified unweighted training bar, replaced by the exact editable formula. The earlier fixed-answer study uses seeds 42-44 and is separate.',
  'round27/evidence/phase2-summary.json, per_corruption, five-seed means. Illustrative RegMixup: lambda=0.5 pixel blend of CIFAR-10 test truck #50089 and airplane #50003, with a 50/50 label target. src/sure_training.py actually samples Beta(10,10); test images here only illustrate the transform and were not training inputs. Gaussian Noise 3 is the corresponding official benchmark slice, not noise added to the mixed image. Pixel mixing differs from random perturbation of one image; this comparison motivates an amplitude-augmentation hypothesis but does not establish the unique cause of SURE weakness.',
  'src/round27_training.py, _hybrid_aux_loss and sure_apr_loss: auxiliary CE is summed over both subsets then divided by full batch size. For an even batch, L_aux = 0.5 L_mix + 0.5 L_APR, and L = L_CE + 0.5 L_aux + 0.5 L_CRL. Five-seed config.json files confirm the weights and apr_fraction=0.5. src/round27_mechanisms.py, clean_apr_mix: source phase precedes reconstruction and clipping. SIRC changes inference ranking only. SAM repeats two forwards at original and perturbed weights, four forwards per update; inference remains one.',
  'round27/evidence/phase2-summary.json and phase2-blind-summary.json. Paired class-stratified near-duplicate-group bootstrap, 2,000 draws; checkpoint-conditioned image-level intervals. Historical vs ensemble risk difference CI: [-5.7343,-5.3931] pp; blind: [-4.8759,-4.5653] pp. 600,000 events per method in each benchmark reuse 10,000 originals.',
  'round27 summaries, sure_apr_sirc_norm_minus_sure_apr_msp: historical AUROC +0.0021003 [0.0016575,0.0025320], blind +0.0017036 [0.0012495,0.0021185]. Incremental risk@90: historical -0.01537 pp [-0.04496,+0.00926], blind -0.02204 pp [-0.05221,+0.00241]. AURC wins count 24 condition means, not 24 significance tests.',
  'outputs/course-materials/case-study-20261206.json, seed 142, IDs 50089 and 50028. Case 50028 compares different predictors; it does not isolate M2 versus MSP on the same checkpoint. Risk percentile 96.0796 is evaluated within Gaussian Noise 3.',
  'round27/evidence/phase2-timing-summary.json, method_means. RTX 5070 Ti Laptop GPU, float32, CPU uint8 input through GPU normalization/forward to CPU prediction/risk. 196,575 recorded requests. Training totals in phase2-summary.json. A CI crossing zero for the difference from SURE does not establish equivalence.',
  'Round 27: clean accuracy 95.634% vs 95.800% SURE; Gaussian Noise 5 accuracy 35.246%. Round 29 evidence/cifar10n-test-results.json and independent audit: separate two-seed noisy-label retraining, APR mean gain +2.02 pp, paired t 95% CI [-0.013,+4.053] pp crosses zero. Animal-10N / Food-101N, cross-dataset generalization and fixed deployment thresholds remain untested.',
  'Round 27 five-seed historical, confirmatory and latency summaries. Conclusion is limited to these evaluated conditions. M1 drives the risk reduction; M2 provides a smaller independent ranking gain.'
];
for (let i = 0; i < 11; i++) {
  const slide = deck.slides.items[i];
  if (slideCount >= 20 && [1, 7].includes(i)) {
    // Preserve the native dataset overview and pixel-verified case comparison.
    slide.speakerNotes.text = spoken[i];
    continue;
  }
  const elements = await deck.inspect({ select: `$.slides[${i}].elements[*]`, include: ['id'] });
  for (const item of elements.records) deck.delete(item.id);
  const owner = i < 5 ? 'Lin Duo' : 'Shao Ziheng';
  slide.speakerNotes.text = [
    { runs: [{ run: 'Notes', style: { bold: true } }] },
    { runs: [`[${owner} | ${timings[i]}] ${spoken[i]}`] }, { runs: [] }, { runs: [] },
    { runs: [{ run: 'Sources', style: { bold: true } }] },
    { bulletCharacter: '•', runs: [sourceNotes[i]] }
  ];
}
let s = deck.slides.items[0];
s.background.fill = C.navy;
rect(s, 'Accent', 48, 168, 8, 310, C.teal);
text(s, 'Course', 'ECE4450J  |  FINAL PROJECT  |  2026-12-09', 72, 54, 1100, 36, 13, '#6ee7b7', true);
text(s, 'Title', 'Can one model recognize\nunreliable predictions\nunder image corruption?', 80, 165, 1100, 250, 38, '#ffffff', true, 'title');
text(s, 'Subtitle', 'Clean-APR training + SIRC-Norm risk scoring', 80, 444, 1100, 66, 24, '#cbd5e1', false, 'subtitle');
text(s, 'Team', 'Lin Duo (524370910195)  |  Shao Ziheng (524370910255)', 80, 575, 1110, 50, 16, '#ffffff');
text(s, 'Study scope', 'ResNet-18  |  CIFAR-10 / CIFAR-10-C  |  Five matched seeds', 80, 644, 1110, 40, 13, '#cbd5e1');

if (slideCount < 20) {
s = deck.slides.items[1];
header(s, 2, 'Confident mistakes motivate selective prediction', 'Source: CIFAR-10 / CIFAR-10-C; Round 27 protocol and high-confidence totals');
panel(s, 'Motivation', '48.92% confident errors', 'Plain model on Gaussian Noise 3\nAmong predictions with MSP ≥ 0.95\n11,879 errors / 24,283 predictions', 48, 154, 562, 192, C.red, 17);
panel(s, 'Metrics', 'What we measure', 'risk@90: error rate in the lowest-risk 90%\nError AUROC: separation of errors\nECE: probability calibration', 636, 154, 596, 192, C.blue, 17);
panel(s, 'Development', 'Clean training and validation', '38,992 training / 3,901 validation images\nNear-duplicate groups kept apart\nCheckpoint and gate fitting: clean validation', 48, 370, 562, 260, C.teal, 17);
panel(s, 'Evaluation', 'Development → confirmation', 'Historical: 12 conditions guided development\nConfirmatory: 12 unseen conditions\nFrozen weights and gates; no further tuning', 636, 370, 596, 260, C.teal, 17);
}

s = deck.slides.items[2];
header(s, 3, 'SURE is a stronger baseline at one backbone pass', 'Source: Round 27 historical summary; original SURE (CVPR 2024)');
table(s, 'Baseline comparison', [['Five-seed mean', 'Passes', 'Accuracy ↑', 'risk@90 ↓', 'ECE ↓'],
  ...[['Plain ResNet-18', 'r16_msp', '1'], ['Deep ensemble', 'r16_ensemble', '3'], ['Original SURE', 'r16_sure', '1']]
    .map(([label, m, passes]) => [label, passes, percent(H[m].accuracy), percent(H[m].risk_at_90), percent(H[m].ece_15_bins)])],
  48, 142, 1184, 168, [368, 128, 230, 230, 228]);
await image(s, 'SURE architecture and modified interfaces', 'r27-sure-architecture-en.png', 48, 318, 1184, 272,
  { left: 0, top: 0.075, right: 0, bottom: 0.205 });
text(s, 'SURE loss formula', 'L_SURE = L_CE + 0.5 L_RegMixup + 0.5 L_CRL', 48, 598, 1184, 38, 21, C.navy, true);
text(s, 'Loss roles', 'CE: classification   |   RegMixup: mixed soft labels   |   CRL: confidence ranked by training correctness', 48, 639, 1184, 30, 14, C.teal);

s = deck.slides.items[3];
header(s, 4, 'Observed weakness: Gaussian noise', 'Source: CIFAR-10 / CIFAR-10-C; Round 27 five-seed means; hypotheses tested by ablation');
text(s, 'Chart heading', 'Classification accuracy (%)', 48, 145, 790, 38, 18, C.navy, true);
bars(s, 'Noise and blur accuracy', ['Motion Blur 5', 'Gaussian Noise 3'], [
  { name: 'Ensemble', values: ['motion_blur-5', 'gaussian_noise-3'].map(c => historical.per_corruption[c].r16_ensemble.accuracy * 100), fill: C.amber },
  { name: 'SURE', values: ['motion_blur-5', 'gaussian_noise-3'].map(c => historical.per_corruption[c].r16_sure.accuracy * 100), fill: C.blue }
], 48, 190, 730, 438, 90);
text(s, 'Example heading', 'RegMixup and Gaussian noise differ', 816, 154, 416, 55, 18, C.navy, true);
text(s, 'Clean image label', 'Clean\nsource', 816, 220, 128, 48, 14, C.navy, true);
text(s, 'Mixup image label', 'RegMixup\nillustration', 960, 220, 128, 48, 14, C.navy, true);
text(s, 'Noisy image label', 'Gaussian\nNoise 3', 1104, 220, 128, 48, 14, C.navy, true);
await image(s, 'Clean CIFAR-10 truck #50089', 'r27-noise-example-clean-id50089.png', 816, 282, 128, 128);
await image(s, 'RegMixup illustration: half truck, half airplane', 'r27-noise-example-regmixup-id50089.png', 960, 282, 128, 128);
await image(s, 'Gaussian Noise 3 truck #50089', 'r27-noise-example-gaussian-noise-3-id50089.png', 1104, 282, 128, 128);
text(s, 'Source label', '100% truck', 816, 422, 128, 52, 12, C.navy);
text(s, 'Mixup target', '50% truck\n50% airplane', 960, 422, 128, 52, 12, C.red);
text(s, 'Noise target', '100% truck', 1104, 422, 128, 52, 12, C.navy);
text(s, 'Transform comparison', 'RegMixup: blend two images and labels\nGaussian: add pixel noise, keep the label', 816, 484, 416, 64, 14, C.navy);
rect(s, 'Hypothesis background', 816, 560, 416, 98, C.light, C.border);
text(s, 'Panel heading', 'Design hypothesis', 832, 570, 384, 32, 18, C.teal, true);
text(s, 'Hypothesis body', 'Amplitude mixing may improve\nrobustness to Gaussian noise', 832, 608, 384, 46, 14, C.navy);

s = deck.slides.items[4];
header(s, 5, 'Two changes within the same inference pass', 'Source: Clean-APR implementation; APR (ICCV 2021); SIRC (ACCV 2022)');
await image(s, 'Real RegMixup and Clean-APR comparison', 'r27-regmixup-vs-apr-en.png', 48, 138, 480, 132);
text(s, 'Hybrid loss formula', 'L_aux = 0.5 L_RegMixup + 0.5 L_APR\nL = L_CE + 0.5 L_aux + 0.5 L_CRL', 560, 142, 672, 72, 19, C.navy, true);
text(s, 'Hybrid target roles', 'RegMixup: soft labels   |   APR: source hard label', 560, 222, 672, 30, 16, C.teal);
text(s, 'Inference scoring boundary', 'CE and CRL retained; SIRC-Norm is inference scoring only', 560, 263, 672, 30, 15, C.blue, true);
await image(s, 'Clean-APR training and SIRC-Norm inference diagram', 'r27-method-diagram-en.png', 48, 304, 1184, 328);
text(s, 'Method takeaway', 'Same auxiliary batch size   |   One inference pass   |   Clean-validation gate', 48, 640, 1184, 30, 14, C.teal, true);

s = deck.slides.items[5];
header(s, 6, 'Lower selective risk on historical and unseen shifts', 'Source: Round 27 summaries; five-seed equal-condition means and paired bootstrap intervals');
text(s, 'Chart heading', 'risk@90 (%)  |  Lower is better', 48, 146, 1184, 40, 19, C.navy, true);
bars(s, 'Historical and confirmatory risk', ['Historical 12 conditions', 'Unseen 12 conditions'], [
  { name: 'Ensemble (3 passes)', values: [H.r16_ensemble.risk_at_90 * 100, B.r16_ensemble.risk_at_90 * 100], fill: C.amber },
  { name: 'SURE (1 pass)', values: [H.r16_sure.risk_at_90 * 100, B.r16_sure.risk_at_90 * 100], fill: C.blue },
  { name: 'Clean-APR + SIRC (1 pass)', values: [H.sure_apr_sirc_norm.risk_at_90 * 100, B.sure_apr_sirc_norm.risk_at_90 * 100], fill: C.teal }
], 48, 194, 780, 432, 27);
panel(s, 'Historical result', 'Historical', '79.34% accuracy\n−5.56 pp risk vs ensemble\n95% CI: [−5.73, −5.39] pp', 860, 160, 372, 220, C.teal, 17);
panel(s, 'Confirmatory result', 'Unseen conditions', '80.51% accuracy\n−4.72 pp risk vs ensemble\n95% CI: [−4.88, −4.57] pp', 860, 408, 372, 220, C.blue, 17);

s = deck.slides.items[6];
header(s, 7, 'Clean-APR drives the gain; SIRC adds error ranking', 'Source: Round 27 component means; AUROC deltas are on matched Clean-APR checkpoints');
table(s, 'Component ablation', [['Variant', 'Hist. Acc ↑', 'Hist. r90 ↓', 'Hist. AUROC ↑', 'Blind AUROC ↑'],
  ...[['Baseline: SURE + MSP', 'r16_sure'], ['M2 only: SURE + SIRC', 'r16_sure_sirc_norm'], ['M1 only: Clean-APR + MSP', 'sure_apr_msp'], ['M1+M2: Clean-APR + SIRC', 'sure_apr_sirc_norm']]
    .map(([label, m]) => [label, percent(H[m].accuracy), percent(H[m].risk_at_90), H[m].error_auroc.toFixed(5), B[m].error_auroc.toFixed(5)])],
  48, 156, 1184, 264, [344, 210, 210, 210, 210], 4);
panel(s, 'M1 contribution', 'M1: most of the improvement', 'GN-3 accuracy: 36.63% → 50.13%\nHist. risk@90: 20.17% → 16.48%', 48, 446, 568, 186, C.teal, 18);
panel(s, 'M2 contribution', 'M2: modest ranking gain', 'AUROC: +0.00210 Hist / +0.00170 Blind\nBoth AUROC intervals above zero\nIncremental risk@90 intervals cross zero', 640, 446, 592, 186, C.blue, 17);

if (slideCount < 20) {
s = deck.slides.items[7];
header(s, 8, 'A corrected prediction and a remaining error', 'Source: Real seed-142 CIFAR-10-C cases; combined rejection example does not isolate M2');
await image(s, 'Real test image comparison', 'r27-corruption-cases-en.png', 48, 142, 1184, 286);
panel(s, 'Corrected case', 'Truck #50089: corrected', 'Plain model: frog at 99.3%\nSURE: frog at 74.7%\nClean-APR: truck at 98.0%', 48, 436, 568, 202, C.teal, 18);
panel(s, 'Remaining error', 'Truck #50028: flagged', 'Combined prediction is still wrong.\nRisk percentile: 96.1%\nRejected at 90% coverage', 640, 436, 592, 202, C.red, 18);
}

s = deck.slides.items[8];
header(s, 9, '2.42-fold lower single-image latency than the ensemble', 'Source: RTX 5070 Ti Laptop GPU; float32; CPU input → GPU inference → CPU prediction and score');
text(s, 'Chart heading', 'Mean latency (ms)  |  Batch size 1', 48, 146, 770, 40, 19, C.navy, true);
bars(s, 'Latency comparison', ['Ensemble', 'SURE', 'Ours'], [{ name: 'Latency', values: [T.r16_ensemble.batch1_mean_ms, T.r16_sure.batch1_mean_ms, T.sure_apr_sirc_norm.batch1_mean_ms], fill: C.teal }], 48, 198, 760, 430, 9, '0.000');
panel(s, 'Scoring overhead', 'SIRC scoring overhead', '+0.087 ms over Clean-APR alone\nSame backbone forward pass', 840, 156, 392, 220, C.blue, 18);
panel(s, 'Training budget', 'Five-seed training time', 'Clean-APR: 16.57 hours\nSURE: 16.72 hours\nSame 200-epoch budget', 840, 404, 392, 224, C.teal, 18);

s = deck.slides.items[9];
header(s, 10, 'Small clean trade-off; strong corruption remains difficult', 'Source: Round 27 clean and per-condition means; SURE (CVPR 2024), Sections 4.1 / 4.4');
panel(s, 'Clean trade-off', 'Clean accuracy trade-off', '95.634% vs 95.800% for SURE\n\nA decrease of 0.166 percentage points', 48, 160, 568, 294, C.amber, 22);
panel(s, 'Strong noise', 'Extreme noise remains hard', 'Gaussian Noise 5\n\nOnly 35.25% accuracy', 640, 160, 592, 294, C.red, 22);
text(s, 'Threshold scope', 'risk@90 sets coverage within each test condition.\nA fixed deployment threshold still needs validation.', 48, 482, 1184, 86, 21, C.navy, true);
text(s, 'Dataset scope', 'CIFAR-10N: two-seed extension in A8; its gain interval crosses zero\nCross-dataset generalization remains untested (Animal / Food pending)', 48, 584, 1184, 72, 18, C.muted);

s = deck.slides.items[10];
header(s, 11, 'One model can outperform the ensemble in this evaluation', 'Source: Round 27 historical, confirmatory and latency summaries; conclusions limited to evaluated shifts');
panel(s, 'Conclusion method', 'What improved', 'Clean-APR provides most of the gain.\n\nSIRC-Norm adds a small error-ranking gain.', 48, 162, 568, 290, C.teal, 22);
panel(s, 'Conclusion evidence', 'What the evidence shows', 'Gains extend to unseen conditions.\n\nSingle-image inference is 2.42× faster than the ensemble.', 640, 162, 592, 290, C.blue, 22);
text(s, 'Q&A', 'Thank you. Questions?', 48, 516, 1184, 76, 30, C.teal, true);
text(s, 'Appendix navigation', 'Backup: A1 Scores | A2 Conditions | A3 Fixed-answer | A4 Ablations | A5 Compute | A6 Blind | A7 Round 28 | A8 Label noise' + (slideCount >= 20 ? ' | A9 Data' : '') + (slideCount >= 21 ? ' | A10 APR ratio' : '') + (slideCount >= 22 ? ' | A11 ECE' : ''), 48, 620, 1184, 40, 10, C.muted);

// Retain appendix exhibits and add the corrections needed to interpret them.
deck.slides.items[11].speakerNotes.text = 'M2 scoring details. On Clean-APR, AUROC improves by 0.00210 historical and 0.00170 blind; the paired intervals exclude zero. Incremental risk@90 intervals cross zero. The 24/24 AURC wins refer to condition means. Norm scoring can change clean ordering as well. See the sealed summary files for exact paired intervals.';
deck.slides.items[13].speakerNotes.append('\nThe 0.37% figure is the newly rejected fraction of high-confidence unanimous errors in the rotated-member fixed-answer analysis. It is not the correction rate of a full ensemble.');
deck.slides.items[16].speakerNotes.append('\nAgainst SURE, combined risk@90 improves in 9/12 blind conditions, with exceptions defocus_blur-1, frost-5 and elastic_transform-1. Against the ensemble, mean accuracy, risk@90 and AUROC improve in 12/12. Counts are descriptive, not per-condition significance tests.');
deck.slides.items[17].speakerNotes.append('\nRound 28 is a post-hoc replay. Its reused blind conditions are diagnostic, not a new untouched confirmatory test. The norm recipe performs better on macro risk@90 in these comparisons; no universal optimality claim is established.');
// Keep A5's provenance table and replace the lower explanation with loss/compute details.
s = deck.slides.items[15];
const a5Body = await deck.inspect({ select: '$.slides[15].elements[*]', include: ['id', 'kind', 'text', 'position'] });
const a5Title = a5Body.records.filter(item => ['Training Cost Breakdown, GPU Measurement Contract & Audit Binding',
  'Training objective, optimization and cost'].includes(item.text));
if (a5Title.length !== 1) throw new Error('Expected the existing A5 title exactly once.');
deck.resolve(a5Title[0].id).text = 'Training objective, optimization and cost';
for (const item of a5Body.records) {
  if (item.position?.top >= 390 && item.position.top < 670) deck.delete(item.id);
}
rect(s, 'A5 loss and compute background', 48, 398, 1184, 272, C.light, C.border);
text(s, 'A5 loss heading', 'Loss and correctness ranking', 64, 407, 570, 30, 17, C.navy, true);
text(s, 'A5 exact objectives', 'SURE: L_CE + 0.5 L_mix + 0.5 L_CRL\nOurs: L_CE + 0.5 L_aux + 0.5 L_CRL\nL_aux = 0.5 L_mix + 0.5 L_APR (even batch)', 64, 446, 570, 77, 14, C.navy);
text(s, 'A5 CRL formula', 'L_CRL(i,j) = max(0, |c_i - c_j|\n  - sign(c_i - c_j) (s_i - s_j))\nc: normalized training correctness, s: MSP', 64, 534, 570, 77, 14, C.navy);
text(s, 'A5 loss source', 'SURE Eq. (1)-(5), Appendix A; sure_training.py\nround27_training.py; soft-label mix / hard-label APR', 64, 622, 570, 42, 10.5, C.muted);
text(s, 'A5 compute heading', 'Optimization and measurement', 658, 407, 556, 30, 17, C.navy, true);
text(s, 'A5 compute detail', 'SAM (rho=0.05): 2 forwards at each of 2 weights\n4 training forwards/update, 1 at inference\nSWA: weight averaging from epoch 120\nCosine head: scale 8.0, SIRC: inference-only\n\nRTX 5070 Ti Laptop GPU, float32\nCPU uint8 input to CPU prediction and risk\n196,575 requests, 5 seeds, 3 repeats\nSaved 195-row/timing audit: max difference 0.0', 658, 446, 556, 215, 14, C.navy);
s.speakerNotes.text = '[Q&A Appendix A5] The original SURE objective is CE + 0.5 RegMixup + 0.5 CRL. Our mainline retains CE and CRL and replaces half the auxiliary batch with source-hard-label APR. Auxiliary losses are summed over their subsets and divided by total batch size; the 50/50 formula applies to an even batch. CRL follows SURE Eq. (5): c is normalized historical training correctness and s is maximum softmax confidence. The implementation retains the author\'s global-min normalization and 1e-7 numerical offset. Cosine(8.0) defines logits; SAM(rho=0.05) optimizes the objective at original and perturbed weights, each with clean and auxiliary forwards, four forwards per update. SWA starts at epoch 120. SIRC-Norm adds inference risk scoring, no loss term or extra backbone pass. Table provenance and compute figures retain the sealed Round 27 summaries. Animal-10N / Food-101N are dataset-specific noisy-label training tasks in SURE Sections 4.1/4.4, untested in this project. Sources: docs/references/2403.00543v1.pdf; src/sure_training.py; src/round27_training.py; round27 evidence and scripts/audit_round27.py.';
const rawOutput = output.replace(/\.pptx$/i, '.artifact.pptx');
try { await fs.access(rawOutput); throw new Error(`Raw output already exists: ${rawOutput}`); }
catch (error) { if (error.code !== 'ENOENT') throw error; }
await (await PresentationFile.exportPptx(deck)).save(rawOutput);
// Native serialization makes the generated package directly openable by desktop PowerPoint.
const nativeSave = spawnSync(option('--python', 'python'), ['-B', '-m', 'scripts.save_presentation_native',
  '--input', rawOutput, '--output', output, '--slides', String(slideCount)], { cwd: ROOT, encoding: 'utf8' });
if (nativeSave.status !== 0) throw new Error(`Native save failed: ${nativeSave.stderr || nativeSave.stdout}`);
console.log(JSON.stringify({ output, slides: slideCount, mainSlides: 11, spokenWords: spoken.join(' ').split(/\s+/).length }));
