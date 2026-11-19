/** Build an editable course deck from verified literal experiment data. */
import fs from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';

const argv = process.argv.slice(2);
function option(name, fallback) {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
}
const workspaceDir = process.cwd();
const runtimeRoot = option('--runtime-root', process.env.CODEX_PRIMARY_RUNTIME_ROOT);
const SKILL_DIR = option('--skill-dir', process.env.PRESENTATIONS_SKILL_DIR);
if (!runtimeRoot || !SKILL_DIR) {
  throw new Error('Pass --runtime-root (dependencies directory) and --skill-dir (Presentations skill).');
}
const modules = path.resolve(runtimeRoot, 'node/node_modules');
const python = path.resolve(runtimeRoot, 'python/python.exe');
process.env.RUNTIME_NODE_MODULES = modules;
const { Presentation, PresentationFile } = await import(pathToFileURL(
  path.join(modules, '@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const { applyPresentationChartFont, finalizePresentation } = await import(pathToFileURL(
  path.join(SKILL_DIR, 'container_tools/artifact_tool_utils.mjs')).href);
const output = path.resolve(option('--output', 'outputs/course-materials/presentation.pptx'));
const build = path.resolve('outputs/course-materials/build');
const review = path.resolve('outputs/course-materials/review/slides');
const dataPath = path.resolve(option('--data', 'outputs/course-materials/course-data.json'));
await fs.mkdir(build, { recursive: true });
await fs.mkdir(review, { recursive: true });
await fs.mkdir(path.dirname(output), { recursive: true });
try {
  await fs.access(output);
  throw new Error(`Output already exists: ${output}`);
} catch (e) {
  if (e.code !== 'ENOENT') throw e;
}
const data = JSON.parse(await fs.readFile(dataPath, 'utf8'));
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const chartPrecision = { significantDigits: 15, maximumAbsoluteError: 0, numericValues: 0 };
function workbookNumber(value) {
  if (!Number.isFinite(value)) throw new Error('Chart number must be finite.');
  const rounded = Number(value.toPrecision(chartPrecision.significantDigits));
  const error = Math.abs(rounded - value);
  if (error > 1e-14) throw new Error('Chart workbook rounding exceeds its declared bound.');
  chartPrecision.maximumAbsoluteError = Math.max(chartPrecision.maximumAbsoluteError, error);
  chartPrecision.numericValues += 1;
  return rounded;
}
for (const [file, digest] of Object.entries(data.source_sha256)) {
  if (sha256(await fs.readFile(file)) !== digest) throw new Error(`Source changed: ${file}`);
}
for (const item of data.cases) {
  if (sha256(await fs.readFile(item.image)) !== item.image_sha256) throw new Error('Case image changed.');
}
const W = 1280, H = 720, FONT = 'Microsoft YaHei';
const DARK = '#172C3F', GRAY = '#526372', BG = '#FFFFFF';
const COLORS = { MSP: '#0072B2', Margin: '#D99000', 'RM-Clean': '#009E73', 'RM-Augmented': '#CC79A7' };
const METHODS = data.methods;
const KINDS = ['gaussian_noise', 'motion_blur', 'fog', 'jpeg_compression'];
const KIND_NAMES = ['Gaussian Noise', 'Motion Blur', 'Fog', 'JPEG'];
const SEVERITIES = [1, 3, 5];
const LABELS = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'];
const metric = (condition, method) => data.metrics[condition].methods[method];
const compare = (key, metricName = 'error_auroc', domain = 'corruption_macro') =>
  data.comparisons.comparisons[key][metricName][domain];
const f = (value, digits = 6) => Number(value).toFixed(digits);
const signed = value => `${value >= 0 ? '+' : ''}${f(value)}`;
const pct = (value, digits = 2) => `${(value * 100).toFixed(digits)}%`;
const ci = item => `[${signed(item.ci95[0])}, ${signed(item.ci95[1])}]`;
const short = name => name.replace('Augmented', 'Aug');
const deck = Presentation.create({ slideSize: { width: W, height: H } });
const records = [];
const tables = [], charts = [];
const provenance = '数据：outputs/final-experiments-20261114-235920-226123，protocol.json、metrics.json、comparisons.json 与 risk-coverage.csv。案例：outputs/final-analysis-20261115-002450-037160。';

function text(slide, value, x, y, width, height, size = 27, color = DARK, bold = false) {
  const shape = slide.shapes.add({ geometry: 'textbox', position: { left: x, top: y, width, height },
    fill: 'none', line: { fill: 'none', width: 0 } });
  shape.text = value;
  shape.text.insets = 0;
  shape.text.style = { typeface: FONT, fontSize: size, color, bold };
  records.at(-1).text.push(value);
  return shape;
}
function slide(title, notes = '', appendix = false) {
  const s = deck.slides.add();
  s.background.fill = BG;
  records.push({ number: records.length + 1, title, appendix, text: [], notes });
  text(s, title, 60, 40, 1150, 78, 42, DARK, true);
  text(s, String(records.length), 1180, 674, 40, 24, 17, GRAY);
  s.speakerNotes.text = `${notes}\n\n${provenance}`;
  return s;
}
function note(s, value, y = 616, height = 46) {
  return text(s, value, 62, y, 1138, height, 23, GRAY);
}
function table(s, rows, widths, y = 162, height = 320, size = 26) {
  const t = s.tables.add({ rows: rows.length, columns: rows[0].length,
    left: 62, top: y, width: 1150, height, columnWidths: widths, values: rows });
  t.borders.assign({ fill: '#D3DEE6', width: 0.75, style: 'solid' });
  t.cells.block({ row: 0, column: 0, rowCount: rows.length, columnCount: rows[0].length }).assign({
    textStyle: { typeface: FONT, fontSize: size, color: DARK },
    margins: { left: 12, right: 12, top: 9, bottom: 9 }, anchor: 'center' });
  t.cells.block({ row: 0, column: 0, rowCount: 1, columnCount: rows[0].length }).assign({
    fill: '#EBF1F5', textStyle: { bold: true } });
  tables.push(records.length);
  records.at(-1).table = rows;
  return t;
}
function chart(s, type, series, categories, position, options = {}) {
  // Excel supports 15 significant decimal digits. Keep every original point,
  // round only the presentation copy, and retain full precision in source data.
  series = series.map(item => ({ ...item, values: item.values.map(workbookNumber),
    ...(item.xValues ? { xValues: item.xValues.map(workbookNumber) } : {}) }));
  const c = s.charts.add(type, {
    position, categories, series,
    hasLegend: true, legend: { position: 'bottom', overlay: false,
      textStyle: { typeface: FONT, fontSize: 23, fill: DARK } },
    chartFill: '#FFFFFF', plotAreaFill: '#FFFFFF',
    xAxis: { textStyle: { typeface: FONT, fontSize: 23, fill: GRAY },
      line: { fill: '#A6B6C2', width: 0.8 }, majorGridlines: null },
    yAxis: { textStyle: { typeface: FONT, fontSize: 22, fill: GRAY },
      numberFormatCode: '0.00', line: { fill: '#A6B6C2', width: 0.8 },
      majorGridlines: { fill: '#E1E8ED', width: 0.7 } },
    ...options,
  });
  applyPresentationChartFont(c, { fontFamily: FONT });
  if (!charts.includes(records.length)) charts.push(records.length);
  records.at(-1).charts ??= [];
  records.at(-1).charts.push({ type, categories, series, pointCount: series.reduce((n, x) => n + x.values.length, 0) });
  return c;
}
function auroc(s, domain, yMin, yMax) {
  const values = domain === 'clean' ? data.metrics.clean.methods : data.macro.methods;
  return chart(s, 'bar', [{ name: 'Error AUROC', values: METHODS.map(m => values[m].error_auroc),
    fill: COLORS['RM-Clean'], points: METHODS.map((m, idx) => ({ idx, fill: COLORS[m] })) }],
    METHODS.map(short), { left: 85, top: 155, width: 1110, height: 345 }, {
      hasLegend: false, barOptions: { direction: 'column', grouping: 'clustered', gapWidth: 120 },
      yAxis: { min: yMin, max: yMax, majorUnit: (yMax - yMin) / 4, numberFormatCode: '0.000',
        textStyle: { typeface: FONT, fontSize: 24 }, majorGridlines: { fill: '#E1E8ED', width: 0.7 } },
      dataLabels: { showValue: true, position: 'outEnd', numberFormatCode: '0.000000',
        textStyle: { typeface: FONT, fontSize: 25, bold: true, fill: DARK } },
    });
}
async function caseImage(s, item, x, y, size) {
  s.images.add({ blob: await fs.readFile(item.image), contentType: 'image/png',
    alt: `${item.category}, clean ID ${item.original_image_id}`, fit: 'contain',
    position: { left: x, top: y, width: size, height: size } });
}
function rc(s, conditions) {
  conditions.forEach((name, j) => {
    text(s, name.replace('gaussian_noise', 'Noise').replace('motion_blur', 'Motion Blur'),
      76 + j * 600, 133, 520, 42, 29, DARK, true);
    const series = METHODS.map(m => ({ name: short(m), values: data.curves[name][m].risk,
      xValues: data.curves[name][m].coverage, line: { fill: COLORS[m], width: 2.4 }, marker: { symbol: 'none' } }));
    for (const v of series) {
      if (v.values.length !== 10000 || v.xValues.length !== 10000) throw new Error('Incomplete RC curve.');
    }
    chart(s, 'scatter', series, [], { left: 58 + j * 600, top: 180, width: 565, height: 400 }, {
      scatterOptions: { style: 'line' },
      xAxis: { min: 0, max: 1, majorUnit: 0.2, numberFormatCode: '0.0', title: 'Coverage',
        textStyle: { typeface: FONT, fontSize: 23 }, majorGridlines: null },
      yAxis: { min: 0, max: name === 'clean' ? 0.06 : name === 'fog-3' ? 0.1 : name === 'motion_blur-3' ? 0.3 : 0.7,
        title: 'Risk', numberFormatCode: '0.00', textStyle: { typeface: FONT, fontSize: 23 },
        majorGridlines: { fill: '#E1E8ED', width: 0.7 } },
    });
  });
}

// 1. Minimal cover, without claims about course approval or authorship.
{
  const s = deck.slides.add(); s.background.fill = BG;
  records.push({ number: 1, title: data.course_metadata.project_title, appendix: false, text: [], notes: '' });
  text(s, '图像分类可靠性估计与拒答', 65, 205, 1150, 100, 58, DARK, true);
  text(s, '冻结 ResNet-18 上的受控比较与失败分析', 67, 326, 1100, 62, 33, GRAY);
  text(s, 'ECE4450J  2026-11-15', 67, 490, 1000, 48, 28);
  text(s, '技术稿，团队署名待确认', 67, 551, 1000, 42, 25, GRAY);
  s.speakerNotes.text = `研究对象是正确性估计和选择性拒答。课程PDF规定7分钟主讲＋3分钟问答，当前20页技术稿尚需重排并计时排练。真实署名、贡献证据与最新Canvas安排待补。\n${provenance}`;
}
// 2. Concrete motivation, using the true dataset label rather than interpreting a tiny image.
{
  const item = data.cases[0];
  const s = slide('高置信度错误与可靠性估计', 'RQ1：组合特征能否比 MSP 和 Margin 更有效地识别错误？RQ2：控制原图、权重和正则后，模拟增强是否改善受扰表现？MSP 来源：Hendrycks & Gimpel，https://arxiv.org/abs/1610.02136');
  await caseImage(s, item, 80, 180, 285);
  text(s, `官方标签 ${LABELS[item.true_label]}\n预测类别 ${LABELS[item.predicted_label]}\nMSP ${f(item.MSP, 3)}，仍然预测错误`, 420, 185, 780, 185, 33);
  text(s, 'RQ1：学习组合特征能否改善错误检测？\nRQ2：模拟增强能否改善选定受扰条件？', 420, 420, 780, 130, 30);
  note(s, 'Clean 原图 ID 59，按预先声明规则选取。整体结论依据完整测试集。');
}
// 3. Native table preserves the split numbers and their roles.
{
  const s = slide('数据划分与冻结分类器', '50,000 张官方训练图按真实类别分层，seed 42，原图索引互斥。CIFAR 适配 ResNet-18 从头训练，SGD lr=0.1、momentum=0.9、weight_decay=0.0005、cosine 200 轮、batch 128。来源：docs/classifier-training.md、docs/project-plan.md。');
  table(s, [['数据', '原图数', '职责'], ['Classifier Train', '40,000', '更新 ResNet-18'],
    ['Reliability Train', '6,000', '拟合 scaler 与 RM'], ['Validation', '4,000', 'checkpoint、开发选择与阈值'],
    ['CIFAR-10 Test', '10,000', '冻结后评估']], [335, 180, 635], 154, 315, 27);
  text(s, '分类器 200 轮，选择第 194 轮。Validation Accuracy 95.50%。\n最终干净 Accuracy 94.97%。所有可靠性方法共享类别预测。', 64, 506, 1138, 100, 27);
}
// 4. Features and learner.
{
  const s = slide('四特征 Logistic Regression', 'correct=1 当预测类别等于官方标签。池化向量未经 L2 归一化。StandardScaler 仅拟合干净 Reliability Train。LR：L2、C=1、lbfgs、class_weight=None、max_iter=2000、tol=1e-8。来源：src/reliability_model.py、docs/rm-clean-mvp.md。');
  table(s, [['特征', '定义'], ['MSP', '最大 softmax 概率'], ['Entropy', '自然对数预测熵'],
    ['Margin', '最大与次大 logit 的差值'], ['Feature Norm', 'FC 前 512 维原始池化向量的 L2 范数']], [285, 865], 152, 340, 28);
  text(s, 'StandardScaler 只拟合 6,000 条干净训练记录。\n两组共用 scaler，输出 P(correct)。三特征 NoNorm 为附加消融。', 64, 524, 1138, 94, 28);
}
// 5. Fair comparison.
{
  const s = slide('干净与增强训练的公平对照', '两组总样本权重均为 6,000，保持相同 C，使正则与损失的相对权重可比。增强图片重新推理和标注，不能继承正确性标签。每原图均匀选择一种 Noise、Gaussian Blur 或 Brightness，参数在训练图片检查后固定。权重与正则来源：https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression');
  table(s, [['模型', '记录数', '单条权重', '原图总权重'], ['RM-Clean', '6,000', '1', '1'],
    ['RM-Augmented', '12,000', '0.5', '1']], [400, 240, 250, 260], 161, 216, 27);
  text(s, '每原图保留一张干净图和一张增强图，增强后重新标注。\nNoise σ 0.02-0.06，Gaussian Blur σ 0.4-0.9，Brightness 0.7-1.3。\n训练错误记录：干净 296，增强 971。', 64, 415, 1138, 164, 27);
  note(s, 'Gaussian Blur 与测试 Motion Blur 不同。训练增强参数未使用最终测试选择。');
}
// 6. Metric directions and fixed thresholds.
{
  const s = slide('首次测试前冻结的评估协议', 'AUROC 中错误为正类；错误分数分别为 1-MSP、-Margin、1-P(correct)。AURC 是 k/n 处右端点风险均值，同分按均匀顺序期望。ECE 使用 15 等宽箱。两千次类别分层配对原图 bootstrap，全部条件和方法共用抽样，95% percentile 区间。来源：outputs/final-protocol-v1.json。');
  text(s, '主指标：Error Detection AUROC\n受扰主对照：12 个条件的 AUROC 差值等权平均\n支持指标：AURC、Risk-Coverage、概率 ECE', 64, 155, 1140, 150, 30);
  table(s, [['方法', '可靠性接受阈值', 'Validation coverage'],
    ...['MSP', 'RM-Clean', 'RM-Augmented'].map(m => [m, f(1 - data.thresholds[m].error_score_max), '90%'])],
    [395, 345, 410], 342, 208, 25);
  note(s, '按原图配对 bootstrap。区间只覆盖固定模型的测试图片不确定性。');
}
// 7. Clean result.
{
  const s = slide('干净 RM 优于 MSP，与 Margin 相近', '干净测试 10,000 张、503 个错误。图的纵轴截取 0.910-0.930 以展示小差异。90% coverage 时，Margin 与两个干净 RM 保留 150 个错误，MSP 151。差值区间不是单个模型 AUROC 区间。');
  auroc(s, 'clean', 0.910, 0.930);
  const a = compare('RM-Clean minus MSP', 'error_auroc', 'clean');
  const b = compare('RM-Clean minus Margin', 'error_auroc', 'clean');
  text(s, `RM-Clean - MSP：${signed(a.delta)}，95% CI ${ci(a)}\nRM-Clean - Margin：${signed(b.delta)}，95% CI ${ci(b)}`, 66, 525, 1144, 92, 27);
}
// 8. Predeclared primary result, including the negative outcome.
{
  const s = slide('四特征增强未改善受扰主指标', '宏平均对 Gaussian Noise、Motion Blur、Fog、JPEG severity 1/3/5 共 12 条件等权。纵轴截取 0.818-0.830。增强减干净的 AUROC 区间包含 0，不能断言存在正收益或严格等效。AURC 差值为正，方向是退化。');
  auroc(s, 'macro', 0.818, 0.830);
  const a = compare('RM-Augmented minus RM-Clean');
  const b = compare('RM-Augmented minus RM-Clean', 'aurc');
  text(s, `增强 - 干净：ΔAUROC ${signed(a.delta)}，95% CI ${ci(a)}\nΔAURC ${signed(b.delta)}，95% CI ${ci(b)}，风险排序退化`, 66, 525, 1150, 92, 26);
}
// 9. Native bar plot contains all twelve condition differences.
{
  const s = slide('增强只在 Noise 三档的点估计改善', '每根柱表示同一条件 RM-Augmented 减 RM-Clean 的 AUROC 点估计。正值是改善。完整配对区间见 comparisons.json，柱图不替代区间推断。');
  const deltas = data.conditions.slice(1).map(n => metric(n, 'RM-Augmented').error_auroc - metric(n, 'RM-Clean').error_auroc);
  const names = KINDS.flatMap((k, i) => SEVERITIES.map(v => `${['Noise', 'Blur', 'Fog', 'JPEG'][i]} ${v}`));
  chart(s, 'bar', [{ name: 'ΔAUROC', values: deltas, fill: COLORS['RM-Augmented'] }], names,
    { left: 62, top: 157, width: 1150, height: 407 }, { hasLegend: false,
      barOptions: { direction: 'column', grouping: 'clustered', gapWidth: 58 },
      xAxis: { tickLabelPosition: 'low', textStyle: { typeface: FONT, fontSize: 22 }, majorGridlines: null },
      yAxis: { title: 'ΔAUROC', min: Math.floor(Math.min(...deltas) / 0.002) * 0.002,
        max: Math.ceil(Math.max(...deltas) / 0.002) * 0.002, majorUnit: 0.002, numberFormatCode: '+0.000;-0.000;0.000',
        textStyle: { typeface: FONT, fontSize: 23 }, majorGridlines: { fill: '#E1E8ED', width: 0.7 } } });
  note(s, '其余九个条件点估计均下降。宏平均需要同时保留局部退化。');
}
// 10. First core figure, accuracy component.
{
  const s = slide('分类器准确率随受扰强度下降', '四类受扰各包含完整 10,000 张测试图，severity 1/3/5。准确率只有共享分类器的一套结果，RM 不更新预测类别。数据来源与官方 CIFAR-10-C 发布：https://zenodo.org/records/2535967');
  chart(s, 'line', KINDS.map((k, i) => ({ name: KIND_NAMES[i], values: SEVERITIES.map(v => data.metrics[`${k}-${v}`].accuracy),
    line: { fill: ['#0072B2', '#D99000', '#009E73', '#CC79A7'][i], width: 3 }, marker: { symbol: 'circle', size: 6 } })),
    SEVERITIES.map(String), { left: 84, top: 150, width: 1110, height: 430 }, {
      xAxis: { title: 'Severity', textStyle: { typeface: FONT, fontSize: 26 }, majorGridlines: null },
      yAxis: { min: 0, max: 1, majorUnit: 0.2, title: 'Accuracy', numberFormatCode: '0%',
        textStyle: { typeface: FONT, fontSize: 25 }, majorGridlines: { fill: '#E1E8ED', width: 0.7 } } });
  note(s, `干净 Accuracy ${pct(data.metrics.clean.accuracy)}，12 条件宏平均 ${pct(data.macro.accuracy)}。`);
}
// 11. First core figure, probability calibration component.
{
  const s = slide('校准改善与错误排序改善可以不同', '四张原生图显示同一受扰族内三种概率方法的 ECE，15 等宽箱。Margin 不是概率，因此不计算 ECE。增强 RM 宏平均 ECE 下降，但 AUROC 未改善，AURC 退化。不同小图共用 0-0.6 纵轴。');
  KINDS.forEach((kind, i) => {
    const x = 62 + (i % 2) * 600, y = 143 + Math.floor(i / 2) * 233;
    text(s, KIND_NAMES[i], x + 18, y, 520, 37, 27, DARK, true);
    chart(s, 'line', ['MSP', 'RM-Clean', 'RM-Augmented'].map(m => ({ name: short(m),
      values: SEVERITIES.map(v => metric(`${kind}-${v}`, m).ece_15_bins),
      line: { fill: COLORS[m], width: 2.7 }, marker: { symbol: 'circle', size: 5 } })), SEVERITIES.map(String),
      { left: x, top: y + 43, width: 545, height: 184 }, { hasLegend: i === 0,
        legend: { position: 'bottom', overlay: false, textStyle: { typeface: FONT, fontSize: 19 } },
        xAxis: { textStyle: { typeface: FONT, fontSize: 22 }, majorGridlines: null },
        yAxis: { min: 0, max: 0.6, majorUnit: 0.2, numberFormatCode: '0%',
          textStyle: { typeface: FONT, fontSize: 22 }, majorGridlines: { fill: '#E1E8ED', width: 0.7 } } });
  });
  note(s, '横轴为 Severity。各图蓝色 MSP，绿色 RM-Clean，紫色 RM-Aug。', 627, 39);
}
// 12. Core RC figure retains every numeric point in editable charts.
{
  const s = slide('拒答的 Risk-Coverage 权衡', '每条 RC 曲线完整保留 k=1..10000 的数值点，无抽稀。横轴 coverage，纵轴接受集错误率，越低越好。同分按均匀顺序期望。代表条件在测试前声明，另外两个条件见附录。');
  rc(s, ['clean', 'gaussian_noise-3']);
  note(s, '大量拒答仍不能保证受扰输入可靠。纵轴尺度分别适配各条件。');
}
// 13. Ablation evidence, keeping the original primary methods.
{
  const s = slide('去 Norm 消融支持特征迁移瓶颈', '开发期 RM-Clean 与 Margin 排序 Spearman 0.999932；Norm 系数由 0.003097 增至 0.225893。独立测试中四特征增强减三特征增强的干净 AUROC -0.004176，区间 [-0.006028,-0.002502]；受扰宏平均 -0.000658，区间 [-0.001118,-0.000209]。系数和相关性不是因果证明，原主模型保持不变。');
  const models = ['RM-Clean', 'RM-NoNorm', 'RM-Augmented', 'RM-Augmented-NoNorm'];
  table(s, [['模型', '干净 AUROC', '受扰宏平均 AUROC'], ...models.map(m => [m.replace('Augmented', 'Aug'),
    f(metric('clean', m).error_auroc), f(data.macro.methods[m].error_auroc)])], [480, 290, 380], 156, 304, 27);
  const d = compare('RM-Augmented-NoNorm minus RM-NoNorm');
  text(s, `三特征增强 - 三特征干净：${signed(d.delta)}\n95% CI ${ci(d)}。收益很小，主模型未替换。`, 64, 514, 1140, 100, 27);
}
// 14. Fixed operational thresholds.
{
  const s = slide('干净阈值不保证受扰风险', '表内各条件均使用 Validation 上固定 RM-Clean 阈值，不能按测试曲线重新选择。不同方法 coverage 不同，接受错误数差值不能当作等覆盖率收益。');
  const names = ['clean', 'gaussian_noise-3', 'gaussian_noise-5'];
  table(s, [['RM-Clean 条件', 'Coverage', '接受数', '保留 Risk'], ...names.map(n => {
    const m = metric(n, 'RM-Clean');
    return [n.replace('gaussian_noise', 'Noise'), pct(m.frozen_coverage), m.frozen_accepted.toLocaleString('en-US'), pct(m.frozen_risk)];
  })], [390, 260, 240, 260], 170, 284, 29);
  text(s, '强 Noise 下，保留集错误率仍然很高。\n固定阈值的覆盖率与风险必须一起报告。', 65, 507, 1135, 104, 31);
}
// 15. Two distinct error cases, without decorative cards.
{
  const s = slide('RM 能识别部分错误，也会漏检', '案例按冻结谓词、条件顺序与最小原图 ID 选择，不重复原图。六类在首个条件 Clean 已找到，不能称为受扰代表案例。此页只解释机制，不用个例替代完整指标。');
  for (const [j, index] of [1, 2].entries()) {
    const item = data.cases[index];
    const x = 82 + 610 * j;
    await caseImage(s, item, x, 185, 235);
    text(s, j === 0 ? 'RM 识别的错误' : 'RM 漏检的错误', x, 445, 525, 43, 31, DARK, true);
    text(s, `ID ${item.original_image_id}，${LABELS[item.true_label]} 预测为 ${LABELS[item.predicted_label]}\nMSP ${f(item.MSP, 3)}，RM-Clean ${f(item['RM-Clean'], 3)}\nRM-Clean：${item['RM-Clean_accepted'] ? '接受' : '人工检查'}`, x, 500, 525, 112, 26);
  }
}
// 16. False rejection and paired model disagreement.
{
  const s = slide('拒答会误拒正确预测，增强也有得失', '展示正确预测被拒绝、增强 RM 识别的错误与增强 RM 漏检的错误。阈值分别冻结，RM-Clean 0.854758，RM-Augmented 0.804385。标签来自官方记录。');
  const headings = ['正确预测被拒绝', '增强 RM 识别错误', '增强 RM 漏检'];
  for (const [j, index] of [3, 4, 5].entries()) {
    const item = data.cases[index], x = 70 + 405 * j;
    await caseImage(s, item, x, 175, 195);
    text(s, headings[j], x, 399, 385, 43, 28, DARK, true);
    text(s, `ID ${item.original_image_id}\n${LABELS[item.true_label]} 预测为 ${LABELS[item.predicted_label]}\nClean ${f(item['RM-Clean'], 3)} ${item['RM-Clean_accepted'] ? '接受' : '拒绝'}\nAug ${f(item['RM-Augmented'], 3)} ${item['RM-Augmented_accepted'] ? '接受' : '拒绝'}`, x, 460, 385, 150, 26);
  }
}
// 17. Demonstration and supported scope.
{
  const s = slide('可运行的可靠性与拒答 Demo', '演示命令 python -m src.demo --gui --device cuda。CPU 将 cuda 改成 cpu。无标签原生 32×32 图片只输出类别、估计可靠性及接受/人工检查，不显示 correct。来源：src/demo.py、docs/final-experiments.md。');
  text(s, '输入：原生 32×32 图像\n输出：预测类别、P(correct)、接受或人工检查\n默认 RM-Clean，支持 MSP 与 RM-Augmented', 66, 170, 1136, 177, 34);
  text(s, 'python -m src.demo --gui --device cuda', 66, 409, 1140, 62, 30, '#0072B2');
  text(s, '已验证 CIFAR-10 十类及本项目受扰条件。\n高可靠性分数仍可能错误，未验证未知类别检测。', 66, 524, 1140, 93, 29);
}
// 18. Main conclusion and limits.
{
  const s = slide('结论与适用范围', 'RQ1：相对 MSP 的部分收益得到支持，相对 Margin 的收益有限。RQ2：四特征增强没有改善预定受扰宏平均 AUROC，AURC 退化。Norm 消融支持域迁移瓶颈。仅一个分类器、划分和增强种子，bootstrap 不覆盖重训和多重比较。CIFAR-10-C 分段摘要核验，整包 MD5 未验证。');
  text(s, 'RM-Clean 改善部分错误检测，强简单基线仍有竞争力。\n四特征增强未改善主指标，概率校准改善可同时发生。\n去 Norm 避免部分退化，三特征增强收益很小。', 67, 160, 1130, 204, 33);
  text(s, '结论限定于固定分类器、划分、增强种子和选定条件。\n区间不覆盖重训不确定性，也未校正多重比较。\n受控负结果与可复现证据构成本项目的主要贡献。', 67, 430, 1130, 165, 29, GRAY);
}
// 19. Remaining predeclared RC conditions.
{
  const s = slide('附录：另外两个代表条件的 RC', '完整保留 Motion Blur 3 与 Fog 3 的每条 10,000 点曲线。代表条件在最终分析前冻结。所有原始点均进入可编辑图表以及独立工作簿。', true);
  rc(s, ['motion_blur-3', 'fog-3']);
  note(s, '图中方法与主结果一致。完整 12 条件 RC 数值保留在实验输出。');
}
// 20. Visible references and AI disclosure, with exact URLs in notes.
{
  const s = slide('附录：来源与 AI 用途', '参考：Hendrycks & Gimpel https://arxiv.org/abs/1610.02136；Guo et al. https://proceedings.mlr.press/v70/guo17a.html；Ovadia et al. https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html；CIFAR-10-C https://zenodo.org/records/2535967；Geifman & El-Yaniv https://arxiv.org/abs/1705.08500。AI实际用途与责任详见docs/course/ai-use-statement.md；课程PDF允许AI并要求工具、协助部分及团队核验披露，最新Canvas补充安排尚未核验。', true);
  text(s, 'Hendrycks & Gimpel，MSP 错误检测基线，2017\nGuo et al.，现代神经网络校准，2017\nOvadia et al.，分布偏移下的不确定性，2019\nGeifman & El-Yaniv，选择性分类，2017\nCIFAR-10-C，官方数据发布，Zenodo 2535967', 65, 155, 1137, 264, 29);
  text(s, 'Codex 协助方案、代码、实验核验和材料整理。\n数值来自保存的实验记录，AI 用途详见独立声明。\n课程允许AI并要求披露；真实署名与贡献证据待补。', 65, 487, 1140, 128, 27, GRAY);
}

const revision = new Date().toISOString().replace(/[-:.]/g, '');
const candidate = path.join(build, `candidate-${revision}.pptx`);
await (await PresentationFile.exportPptx(deck)).save(candidate);
console.log(JSON.stringify({ stage: 'draft_exported', slides: records.length, charts, tables }));
await fs.writeFile(path.join(build, 'deck-content.json'), JSON.stringify({
  source_sha256: sha256(await fs.readFile(dataPath)), chartPrecision, slides: records,
}, null, 2));
const notes = records.map(r => `## ${r.number}. ${r.title}${r.appendix ? '（备选）' : ''}\n\n${r.text.slice(1).join('\n\n')}\n\n讲稿：${r.notes || '介绍研究对象和项目背景。'}\n`).join('\n');
await fs.writeFile(path.resolve('docs/course/presentation.md'), `# Presentation 讲稿与来源\n\n现有技术稿18页主讲、2页备选。课程PDF规定7分钟主讲＋3分钟问答，尚需重排并计时排练；真实署名、贡献证据与最新Canvas安排待补。\n\n${notes}\n所有页的原始数据与论文链接保留在 PPTX 讲者备注中。\n`, 'utf8');

// Preview before finalization as well, so a native renderer failure is observable.
for (const [index, s] of deck.slides.items.entries()) {
  const blob = await deck.export({ slide: s, format: 'png', scale: 1.25 });
  await fs.writeFile(path.join(review, `slide-${String(index + 1).padStart(2, '0')}.png`), new Uint8Array(await blob.arrayBuffer()));
  console.log(JSON.stringify({ stage: 'preview', slide: index + 1 }));
}
await finalizePresentation({
  workspaceDir, candidatePath: candidate, finalPath: output, pythonExecutable: python,
  integrityValidatorPath: path.join(SKILL_DIR, 'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath: path.join(SKILL_DIR, 'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs: ['--expected-slide-size-emu', '12192000,6858000', '--validate-bullet-geometry', '--validate-heading-fit',
    ...tables.flatMap(n => ['--require-native-table-slide', String(n)])],
  explicitTotalSlideCount: 20, requiredNativeTableOwnerSlides: tables, requiredNativeChartOwnerSlides: charts,
  materializeLiteralChartWorkbooks: true,
  fontPolicy: { basis: 'design', families: [FONT] }, verifyArtifactToolImport: true,
  receiptPath: path.join(build, `${path.basename(output)}.validation.json`),
});
console.log(JSON.stringify({ stage: 'finalized', output, slides: 20, nativeCurvePoints: 160000 }));
