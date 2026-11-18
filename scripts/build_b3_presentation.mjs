/** Seven-minute editable course presentation from fixed B3 evidence. */
import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';

const args = process.argv.slice(2);
const option = (name, fallback) => args.includes(name) ? args[args.indexOf(name) + 1] : fallback;
const root = process.cwd();
const runtime = option('--runtime-root', process.env.CODEX_PRIMARY_RUNTIME_ROOT);
const skill = option('--skill-dir', process.env.PRESENTATIONS_SKILL_DIR);
if (!runtime || !skill) throw new Error('Pass runtime and Presentations skill paths.');
process.env.RUNTIME_NODE_MODULES = path.join(runtime, 'node/node_modules');
const { Presentation, PresentationFile, FileBlob } = await import(pathToFileURL(
  path.join(runtime, 'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const { applyPresentationChartFont, finalizePresentation } = await import(pathToFileURL(
  path.join(skill, 'container_tools/artifact_tool_utils.mjs')).href);
const sourcePath = path.resolve(option('--source', 'outputs/course-materials/deliverables/presentation.pptx'));
const analysisPath = path.resolve(option('--analysis', 'outputs/b3-analysis-20261117-v3'));
const ensemblePath = path.resolve(option('--ensemble', 'outputs/b3-ensemble-20261117-161741/evaluation-v3'));
const auditPath = path.resolve(option('--audit', 'outputs/b3-ensemble-20261117-161741/audit-verified-v2'));
const outputRoot = path.resolve(option('--output-root', 'outputs/course-delivery-20261117'));
const finalPath = path.join(outputRoot, 'deliverables', option('--filename', 'presentation.pptx'));
const build = path.join(outputRoot, 'build', `slides-${new Date().toISOString().replace(/[-:.]/g, '')}`);
const review = path.join(outputRoot, 'review/slides');
await fs.mkdir(build, { recursive: true });
await fs.mkdir(review, { recursive: true });
await fs.mkdir(path.dirname(finalPath), { recursive: true });
try { await fs.access(finalPath); throw new Error('Final deck already exists.'); }
catch (error) { if (error.code !== 'ENOENT') throw error; }
const readJson = async file => JSON.parse(await fs.readFile(file, 'utf8'));
const original = await readJson(path.join(root, 'outputs/final-experiments-20261114-235920-226123/summary.json'));
const ensemble = await readJson(path.join(ensemblePath, 'summary.json'));
const eda = await readJson(path.join(analysisPath, 'eda.json'));
const cases = (await readJson(path.join(analysisPath, 'cases.json'))).cases;
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
async function checkManifest(directory) {
  const manifest = await readJson(path.join(directory, 'manifest.json'));
  const summary = await readJson(path.join(directory, 'summary.json'));
  if (hash(await fs.readFile(path.join(directory, 'manifest.json'))) !== summary.manifest_sha256) throw new Error('Manifest hash changed');
  for (const [name, digest] of Object.entries(manifest)) {
    if (hash(await fs.readFile(path.join(directory, name))) !== digest) throw new Error(`Evidence changed: ${name}`);
  }
}
await checkManifest(analysisPath);
await checkManifest(ensemblePath);
await checkManifest(auditPath);
const audit = await readJson(path.join(auditPath, 'summary.json'));
const metadata = await readJson(path.join(root, 'docs/course/course-metadata.json'));
const teamText = metadata.members.map(member => `${member.name} (${member.student_id})`).join('  /  ');
if (!audit.member_probability_and_label_checks
    || audit.audited_run?.manifest_sha256 !== hash(await fs.readFile(path.join(ensemblePath, 'manifest.json')))
    || audit.audited_run?.summary_sha256 !== hash(await fs.readFile(path.join(ensemblePath, 'summary.json')))) {
  throw new Error('Successful audit must match this exact evaluation.');
}
// Import the source to retain its size/style and remove its dense technical slides.
const deck = await PresentationFile.importPptx(await FileBlob.load(sourcePath));
if (deck.slides.items.length !== 20) throw new Error('Expected original 20-slide technical deck.');
deck.slides.delete(Array.from({ length: 20 }, (_, i) => i));
const W = 1280, H = 720, FONT = 'Microsoft YaHei';
const DARK = '#172C3F', GRAY = '#526372';
const COLORS = ['#0072B2', '#D99000', '#009E73', '#CC79A7', '#6F55A5'];
const records = [], chartOwners = [], tableOwners = [];
const fmt = (value, digits = 4) => Number(value).toFixed(digits);
const pct = (value, digits = 2) => `${(value * 100).toFixed(digits)}%`;
const provenance = `原正式实验：outputs/final-experiments-20261114-235920-226123。Ensemble历史测试扩展：${path.relative(root, ensemblePath)}。EDA与案例：${path.relative(root, analysisPath)}。`;

function text(slide, content, x, y, width, height, size = 28, bold = false, color = DARK) {
  const shape = slide.shapes.add({ geometry: 'textbox', position: { left: x, top: y, width, height },
    fill: 'none', line: { fill: 'none', width: 0 } });
  shape.text = content;
  shape.text.insets = 0;
  shape.text.style = { typeface: FONT, fontSize: size, bold, color };
  records.at(-1).text.push(content);
  return shape;
}
function add(title, seconds, talk, appendix = false) {
  const slide = deck.slides.add({ width: W, height: H });
  slide.background.fill = '#FFFFFF';
  slide.hidden = appendix;
  records.push({ number: records.length + 1, title, seconds, talk, appendix, text: [] });
  text(slide, title, 60, 40, 1150, 78, 42, true);
  text(slide, String(records.length), 1180, 675, 40, 24, 17, false, GRAY);
  slide.speakerNotes.text = `${seconds ? `计划用时${seconds}秒。` : '问答备选。'}${talk}\n\n${provenance}`;
  return slide;
}
function table(slide, rows, widths, y = 160, height = 340, size = 26) {
  const object = slide.tables.add({ rows: rows.length, columns: rows[0].length, left: 62, top: y,
    width: 1150, height, columnWidths: widths, values: rows });
  object.borders.assign({ fill: '#D3DEE6', width: .75, style: 'solid' });
  object.cells.block({ row: 0, column: 0, rowCount: rows.length, columnCount: rows[0].length }).assign({
    textStyle: { typeface: FONT, fontSize: size, color: DARK },
    margins: { left: 12, right: 12, top: 9, bottom: 9 }, anchor: 'center' });
  object.cells.block({ row: 0, column: 0, rowCount: 1, columnCount: rows[0].length }).assign({
    fill: '#EBF1F5', textStyle: { bold: true } });
  tableOwners.push(records.length);
  records.at(-1).table = rows;
}
function chart(slide, type, categories, series, position, options = {}) {
  const rounded = series.map(s => ({ ...s, values: s.values.map(v => Number(v.toPrecision(15))),
    ...(s.xValues ? { xValues: s.xValues.map(v => Number(v.toPrecision(15))) } : {}) }));
  const object = slide.charts.add(type, { position, categories, series: rounded,
    hasLegend: true, legend: { position: 'bottom', overlay: false, textStyle: { typeface: FONT, fontSize: 23, fill: DARK } },
    chartFill: '#FFFFFF', plotAreaFill: '#FFFFFF',
    xAxis: { textStyle: { typeface: FONT, fontSize: 23 }, majorGridlines: null },
    yAxis: { textStyle: { typeface: FONT, fontSize: 22 }, numberFormatCode: '0.00', majorGridlines: { fill: '#E1E8ED', width: .7 } }, ...options });
  applyPresentationChartFont(object, { fontFamily: FONT });
  if (!chartOwners.includes(records.length)) chartOwners.push(records.length);
  records.at(-1).charts ??= [];
  records.at(-1).charts.push({ type, categories, series: rounded });
}

{
  const s = add('图像干扰下的分类可靠性', 35,
    '我们关注分类器能否识别自己的不可靠预测。实验比较简单置信度、学习型可靠性评分，并增加小型ensemble对照。主要结果包括有限收益、校准与排序的区别，以及噪声下的高置信失败。');
  text(s, 'ECE4450J B3', 64, 186, 1000, 58, 34, true);
  text(s, '简单置信度、学习型评分与三模型 Ensemble', 64, 285, 1140, 95, 38);
  text(s, '同一数据协议下的受控比较与失败分析', 64, 431, 1130, 65, 31, false, GRAY);
  text(s, teamText || '团队姓名与学号待补', 64, 571, 1100, 46, 24, false, GRAY);
}
{
  const s = add('数据划分与错误标签', 55,
    '五万训练原图按类分成四万分类器训练、六千可靠性训练与四千Validation。可靠性训练只有296个错误，约4.93%。每种受扰条件共享一万测试原图，因此按原图配对。Ensemble训练使用相同划分，模型随机种子改变不会重新划分数据。');
  table(s, [['数据', '原图数', '用途'], ['Classifier Train', '40,000', '三成员各自训练200轮'],
    ['Reliability Train', '6,000', '拟合四特征RM，296个错误'], ['Validation', '4,000', '选checkpoint和接受阈值'],
    ['Test及12受扰条件', '10,000', '相同原图，配对统计']], [340, 180, 630], 152, 344, 26);
  text(s, '类别分层，每类4,000／600／400张。错误标签占4.93%。', 64, 534, 1140, 49, 27);
  text(s, '13万条件记录来自1万原图。Ensemble为已用测试的固定扩展。', 64, 601, 1140, 45, 24, false, GRAY);
}
{
  const s = add('可靠性评分与三模型 Ensemble', 60,
    'MSP直接取最大softmax概率，Margin取最高与次高原始logit之差。RM标准化MSP、熵、margin和表示范数，用逻辑回归预测正确概率，分类答案保持不变。Ensemble则平均三个成员的类别概率，可改变分类答案，因此重新计算错误标签。所有阈值仅在干净Validation选取。');
  table(s, [['方法', '输入与决定', '主干前向'], ['MSP／Margin', '输出概率或原始logit差', '1次'],
    ['RM-Clean', 'MSP、Entropy、Margin、Norm经LR', '1次'], ['Ensemble-MSP', '三成员softmax概率等权平均', '3次']], [260, 700, 190], 154, 276, 27);
  text(s, 'RM保持原类别。Ensemble按平均概率重算类别及错误标签。', 64, 478, 1140, 58, 29);
  text(s, 'AUROC评估错误排序，ECE评估概率校准，risk@90评估固定接受预算。', 64, 577, 1140, 65, 26, false, GRAY);
}
{
  const s = add('实验1：干净错误排序与接受风险', 60,
    `原RM相对MSP的AUROC改善有配对区间支持，相对Margin差值接近零。90%接受预算下原RM和Margin各漏150错，MSP漏151错。新增Ensemble干净准确率${pct(ensemble.clean['Ensemble-MSP'].accuracy)}，AUROC${fmt(ensemble.clean['Ensemble-MSP'].error_auroc, 6)}，risk@90为${pct(ensemble.clean['Ensemble-MSP'].risk_at_90pct_coverage)}。Ensemble可以改变分类本身，必须把准确率变化与排序结果一起看。`);
  const names = ['MSP', 'Margin', 'RM-Clean', 'Ensemble-MSP'];
  chart(s, 'bar', names.map(n => n.replace('-MSP', '')), [{ name: '干净Error AUROC', values: names.map(n => ensemble.clean[n].error_auroc),
    points: names.map((n, i) => ({ idx: i, fill: COLORS[i] })), fill: COLORS[0] }],
    { left: 68, top: 158, width: 1140, height: 339 }, { hasLegend: false,
      barOptions: { direction: 'column', grouping: 'clustered' },
      yAxis: { min: .85, max: .98, numberFormatCode: '0.00', textStyle: { typeface: FONT, fontSize: 24 }, majorGridlines: { fill: '#E1E8ED', width: .7 } },
      dataLabels: { showValue: true, position: 'outEnd', numberFormatCode: '0.0000', textStyle: { typeface: FONT, fontSize: 27, bold: true } } });
  text(s, `原RM−MSP：+0.005290，95% CI [0.002486, 0.008459]`, 64, 523, 1140, 43, 27);
  text(s, `risk@90：MSP ${pct(ensemble.clean.MSP.risk_at_90pct_coverage)}，RM ${pct(ensemble.clean['RM-Clean'].risk_at_90pct_coverage)}，Ensemble ${pct(ensemble.clean['Ensemble-MSP'].risk_at_90pct_coverage)}`, 64, 584, 1140, 53, 27);
}
{
  const s = add('实验2：模拟增强的排序与校准', 55,
    '两种RM使用相同六千原图、共享scaler与正则参数。干净和增强视图各权重0.5，使每原图总权重固定为1。增强主指标宏平均AUROC差值-0.000361，区间跨零，未确认改善；ECE从10.55%降至8.54%，校准改善同时伴随AURC退化。去Norm可避免部分退化，说明特征关系存在条件迁移。');
  table(s, [['12条件宏平均', 'RM-Clean', 'RM-Augmented'], ['Error AUROC', fmt(original.corruption_macro.methods['RM-Clean'].error_auroc, 6), fmt(original.corruption_macro.methods['RM-Augmented'].error_auroc, 6)],
    ['ECE15', pct(original.corruption_macro.methods['RM-Clean'].ece_15_bins), pct(original.corruption_macro.methods['RM-Augmented'].ece_15_bins)],
    ['AURC', fmt(original.corruption_macro.methods['RM-Clean'].aurc, 6), fmt(original.corruption_macro.methods['RM-Augmented'].aurc, 6)]], [460, 345, 345], 157, 284, 28);
  text(s, 'AUROC差值−0.000361，95% CI [−0.000826, +0.000084]', 64, 482, 1140, 58, 28);
  text(s, '校准改善未转化为预定错误排序收益。去Norm是单列消融。', 64, 579, 1140, 62, 27, false, GRAY);
}
{
  const s = add('受扰质量与推理成本', 55,
    `Ensemble受扰准确率宏平均${pct(ensemble.corruption_macro['Ensemble-MSP'].accuracy)}，MSP基分类器${pct(ensemble.corruption_macro.MSP.accuracy)}。我们同时列Error AUROC、risk@90、ECE和完整三次前向成本。数字来自同一组固定历史测试，各模型自己的错误标签。拒答质量仍需结合覆盖预算，平均置信度更低并不自动说明错误更少。`);
  const rows = [['12条件宏平均', 'MSP', 'RM-Clean', 'Ensemble']];
  for (const [label, field, percent] of [['Accuracy', 'accuracy', true], ['Error AUROC', 'error_auroc', false], ['risk@90', 'risk_at_90pct_coverage', true], ['ECE15', 'ece_15_bins', true]]) {
    rows.push([label, ...['MSP', 'RM-Clean', 'Ensemble-MSP'].map(n => percent ? pct(ensemble.corruption_macro[n][field]) : fmt(ensemble.corruption_macro[n][field], 4))]);
  }
  table(s, rows, [310, 280, 280, 280], 151, 330, 27);
  text(s, `同轮batch1平均延迟：MSP ${fmt(ensemble.cost['1'].MSP.mean_ms, 2)} ms，RM ${fmt(ensemble.cost['1']['RM-Clean'].mean_ms, 2)} ms，Ensemble ${fmt(ensemble.cost['1']['Ensemble-MSP'].mean_ms, 2)} ms`, 64, 519, 1140, 73, 27);
  text(s, '驻留CPU输入至CPU分数，包含传输与聚合。已用测试扩展，无新增独立确认。', 64, 612, 1140, 38, 22, false, GRAY);
}
{
  const record = cases[0];
  const s = add('受扰高置信错误与拒答失败', 60,
    `固定规则选取ID${record.original_image_id}，官方标签${record.true_class}。同原图在干净条件分类正确，Noise3错且MSP很高，RM仍接受。全体Noise3中原RM只接受38.20%，接受部分错误率仍44.3194%。该案例是事后描述，不能作为选择模型或证明所有高分预测都失败的依据。`);
  for (const [i, view] of record.views.entries()) {
    const x = 62+i*299;
    s.images.add({ blob: await fs.readFile(view.image), contentType: 'image/png', alt: `CIFAR ID ${record.original_image_id} ${view.condition}`,
      fit: 'contain', position: { left: x, top: 190, width: 257, height: 257 } });
    text(s, view.severity === 0 ? 'Clean' : `Noise ${view.severity}`, x, 137, 257, 43, 27, true);
    text(s, `${view.predicted_class} ${view.correct ? '正确' : '错误'}\nMSP ${fmt(view.msp, 3)}\nRM ${fmt(view.rm_clean, 3)} ${view.rm_accept ? '接受' : '拒答'}`, x, 472, 270, 122, 24);
  }
  text(s, 'Noise3：接受38.20%，接受内错误率44.32%。干净阈值没有受扰风险保证。', 64, 618, 1140, 41, 24, false, GRAY);
}
{
  const s = add('发现与适用范围', 40,
    '课程贡献是固定协议的比较、负结果与可复现分析。原RM对MSP有有限排序收益，增强改善ECE但未确认主指标改善。Ensemble结果说明多模型质量必须同时考察准确率、接受风险和成本。高置信错误仍存在，阈值也会迁移。只使用固定分类器与选定干扰，历史测试扩展不是新的独立确认。AI协助已披露，每位成员需独立核验并解释流程。');
  text(s, '原RM的排序收益有限，强简单分数仍有竞争力。', 65, 173, 1140, 74, 32);
  text(s, '模拟增强的ECE收益与错误检测收益可以不同。', 65, 285, 1140, 74, 32);
  text(s, '多模型比较同时报告分类变化、接受风险与成本。', 65, 397, 1140, 74, 32);
  text(s, '固定模型与选定干扰，单次ensemble训练。历史测试已用。\nAI用途已披露，真实个人贡献与人工排练记录待补。', 65, 539, 1140, 98, 25, false, GRAY);
}
{
  const s = add('附录：特征冗余与失败案例', 0,
    `训练MSP与Entropy Spearman为${fmt(eda.training_spearman[0][1], 6)}，不能把相关性解释为因果或信息上限。案例按固定谓词选择，完整三张原图十二视图保存在分析目录。`, true);
  text(s, `Reliability Train的MSP–Entropy Spearman：${fmt(eda.training_spearman[0][1], 6)}`, 64, 145, 1140, 53, 30);
  const rows = [['案例', 'ID与真类', 'Noise3分类／RM决定']];
  for (const item of cases) {
    const view = item.views.find(v => v.severity === 3);
    rows.push([item.category === 'high_confidence_wrong' ? '高置信漏错' : item.category === 'wrong_rejected' ? '错误被拒' : '正确被拒',
      `${item.original_image_id} ${item.true_class}`, `${view.predicted_class} ${view.correct ? '正确' : '错误'}，${view.rm_accept ? '接受' : '拒答'}`]);
  }
  table(s, rows, [320, 330, 500], 243, 273, 28);
  text(s, '相关性提示特征重复，不能证明信息上限。案例不参与调参。', 64, 587, 1140, 50, 27, false, GRAY);
}
{
  const s = add('附录：复现与团队问答', 0,
    '论文：MSP https://arxiv.org/abs/1610.02136，Deep Ensembles https://arxiv.org/abs/1612.01474，Calibration https://proceedings.mlr.press/v70/guo17a.html。数据：CIFAR-10-C https://zenodo.org/records/2535967。AI实际用途见docs/course/ai-use-statement.md，真实成员贡献见docs/course/individual-contributions.md。', true);
  text(s, '为什么同划分、同预算、独立初始化？\n为什么平均概率后重算错误标签？\n为什么ECE下降不保证risk@90下降？\n为什么历史测试扩展不能称为新的独立确认？', 64, 155, 1130, 276, 31);
  text(s, '模型、阈值、逐样本预测与配对抽样保存可复算。\nCodex协助代码、实验核验与材料，团队负责理解和人工核验。', 64, 483, 1140, 121, 27, false, GRAY);
}

if (records.filter(r => !r.appendix).reduce((sum, r) => sum+r.seconds, 0) !== 420) throw new Error('Talk time plan is not seven minutes.');
const candidatePath = path.join(build, 'candidate.pptx');
await (await PresentationFile.exportPptx(deck)).save(candidatePath);
const sources = [sourcePath, path.join(analysisPath, 'manifest.json'), path.join(ensemblePath, 'manifest.json'),
  path.join(ensemblePath, 'summary.json'), path.join(auditPath, 'manifest.json'),
  path.join(root, 'docs/course/course-metadata.json'), path.join(root, 'scripts/build_b3_presentation.mjs')];
const sourceSha256 = Object.fromEntries(await Promise.all(sources.map(async file => [file, hash(await fs.readFile(file))])));
await fs.writeFile(path.join(build, 'content.json'), JSON.stringify({ sourcePath, analysisPath, ensemblePath, auditPath,
  sourceSha256, slides: records }, null, 2));
for (const [i, slide] of deck.slides.items.entries()) {
  const png = await deck.export({ slide, format: 'png', scale: 1.25 });
  await fs.writeFile(path.join(review, `slide-${String(i+1).padStart(2, '0')}.png`), new Uint8Array(await png.arrayBuffer()));
  console.log(JSON.stringify({ stage: 'rendered', slide: i+1 }));
}
await finalizePresentation({ workspaceDir: root, candidatePath, finalPath,
  pythonExecutable: path.join(runtime, 'python/python.exe'),
  integrityValidatorPath: path.join(skill, 'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath: path.join(skill, 'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs: ['--expected-slide-size-emu', '12192000,6858000', '--validate-bullet-geometry', '--validate-heading-fit',
    ...tableOwners.flatMap(n => ['--require-native-table-slide', String(n)])],
  explicitTotalSlideCount: 10, requiredNativeTableOwnerSlides: tableOwners, requiredNativeChartOwnerSlides: chartOwners,
  materializeLiteralChartWorkbooks: true, fontPolicy: { basis: 'reference', families: [FONT], referencePath: sourcePath,
    referenceSha256: hash(await fs.readFile(sourcePath)) }, verifyArtifactToolImport: true,
  receiptPath: path.join(build, 'presentation.validation.json') });
const notes = records.map(r => `## ${r.number}. ${r.title}${r.appendix ? '（隐藏备选）' : `（计划${r.seconds}秒）`}\n\n${r.text.filter(t => t !== r.title && t !== String(r.number)).join('\n\n')}\n\n讲稿：${r.talk}\n`).join('\n');
await fs.writeFile(path.join(root, 'docs/course/presentation.md'), `# 七分钟展示讲稿\n\n8页主讲，2页隐藏备选，主讲计划共420秒。团队：${teamText || '待填写'}。实际人工排练与个人贡献记录待补。来源与复现路径保留在PPTX讲者备注。\n\n${notes}`, 'utf8');
console.log(JSON.stringify({ finalPath, slides: 10, mainSlides: 8, plannedSeconds: 420 }));
