"""Explain the audited round15 comparison using compact tables and original curves."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv, write_json
from src.round14_data import read_json
from src.round15_delivery import display
from src.round15_execution import BASE, DOCS, ROOT, completed, now


DOMAINS = {'stl-new': '新增 STL 同来源样本', 'cinic-valid': '历史 CINIC', 'stl': '历史 STL'}
VIEWS = {'clean': '干净', 'augmented': '配对受扰'}
BASELINES = ('MSP', 'Margin', 'DOCTOR', 'Deep Ensemble', 'RM-Clean', 'R0',
             'Original-always', 'Original-B-always', 'Current', 'Current-B', 'Selected', 'Selected-always')


def average(points, section, key):
    values = [point[section][key] for point in points]
    return None if any(value is None for value in values) else float(np.mean(values))


def interval(row, field):
    return f'[{100 * row[field][0]:+.4f}, {100 * row[field][1]:+.4f}]'


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
            *['| ' + ' | '.join(str(value) for value in row) + ' |' for row in rows], '']


def means(domain, values):
    rows = []
    for method in values['methods']:
        for view in VIEWS:
            points = [point[method][view] for point in values['points']]
            row = {'domain': domain, 'method': method, 'method_name': display(method), 'view': view,
                   'originals': values['samples'], 'independent_groups': values['independent_groups'], 'seeds': 5,
                   'M': values['method_M'][method]['mean']}
            for key in ('accuracy', 'risk_at_80', 'risk_at_90', 'risk_at_95', 'error_auroc', 'error_ap', 'aurc'):
                row[key] = float(np.mean([point[key] for point in points]))
            for section in ('classification', 'error_calibration', 'gate'):
                for key in points[0][section]:
                    row[section + '_' + key] = average(points, section, key)
            for section in ('correction', 'high_confidence_error', 'acceptance_migration'):
                for key in points[0][section]:
                    if isinstance(points[0][section][key], bool):
                        continue
                    row[section + '_' + key] = (average(points, section, key) if 'rate' in key or 'fraction' in key
                                                else sum(point[section][key] for point in points))
            for subset in ('all', 'called', 'not_called'):
                for key in points[0]['complementarity'][subset]:
                    items = [point['complementarity'][subset][key] for point in points]
                    row['complementarity_' + subset + '_' + key] = (None if any(item is None for item in items)
                                                                  else float(np.mean(items)))
            row['accepted_errors_total'] = sum(point['accepted_errors_at_90'] for point in points)
            rows.append(row)
    return rows


def quality_figures(final, cost, evaluation, assets, bindings):
    colors = {'MSP': '#7c8793', 'Current': '#235c87', 'Selected': '#00897b',
              'Selected-always': '#b98142', 'Deep Ensemble': '#7e57a0'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for index, (domain, values) in enumerate(final['domains'].items()):
        row = values['comparisons']['Selected minus Current']['M']
        for offset, field, color, marker in ((-.12, 't95', '#235c87', 'o'), (.12, 'hierarchical95', '#00897b', 's')):
            low, high = np.array(row[field]) * 100
            axes[0].plot([low, high], [index + offset] * 2, color=color, linewidth=2)
            axes[0].scatter(100 * row['mean'], index + offset, color=color, marker=marker, s=24,
                            label=('seed t 95%' if field == 't95' else '层次 bootstrap 95%') if index == 0 else None)
    axes[0].axvline(0, color='#69737d', linewidth=1)
    axes[0].set_yticks(range(3), list(DOMAINS.values()))
    axes[0].invert_yaxis()
    axes[0].set(xlabel='新方案 − 现行方案的 M 差（百分点）', title='保留结果的错误没有稳定减少')
    axes[0].legend(fontsize=8)
    x = np.arange(4)
    for method, offset in (('Current', -.18), ('Selected', .18)):
        values = [100 * np.mean([p[method]['clean']['accuracy'] for p in domain['points']])
                  for domain in final['domains'].values()]
        diagnostic_method = final['recipe'] if method == 'Selected' else method
        values += [100 * np.mean([p[diagnostic_method]['clean']['accuracy'] for p in final['diagnostics']['cifar-clean']])]
        bars = axes[1].bar(x + offset, values, .36, label=display(method), color=colors[method])
        axes[1].bar_label(bars, fmt='%.2f', fontsize=8, padding=3)
    axes[1].set_xticks(x, ['新增 STL', '历史 CINIC', '历史 STL', 'CIFAR-10'])
    axes[1].set(ylim=(60, 100), ylabel='干净分类准确率（%）', title='整体分类准确率提高')
    axes[1].legend(fontsize=8, loc='upper left')
    fig.savefig(assets / 'quality-and-accuracy.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for (domain, values), axis in zip(final['domains'].items(), axes):
        for method in ('MSP', 'Current', 'Selected', 'Deep Ensemble'):
            curves = []
            for group in range(1, 6):
                saved_name = final['recipe'].replace('/', '__') if method == 'Selected' else method
                path = evaluation / domain / f'group-{group}' / f'{saved_name}-risk-coverage.npz'
                bindings[path.relative_to(ROOT).as_posix()] = digest(path)
                with np.load(path, allow_pickle=False) as saved:
                    curves.append(saved['risk'].mean(axis=0))
                    coverage = saved['coverage']
            rows = np.flatnonzero(coverage >= .5)[::max(1, len(coverage) // 500)]
            axis.plot(100 * coverage[rows], 100 * np.mean(curves, axis=0)[rows],
                      color=colors[method], label=display(method), linewidth=1.5)
        axis.set(title=DOMAINS[domain], xlabel='保留比例（%）', ylabel='接受错误风险（%）')
        axis.legend(fontsize=7)
    fig.savefig(assets / 'formal-risk-coverage.png', dpi=160)
    plt.close(fig)

    points = [p['Selected'][v] for p in final['domains']['stl-new']['points'] for v in VIEWS]
    totals = {key: sum(p['acceptance_migration'][key] for p in points)
              for key in ('common_corrected', 'common_spoiled', 'exiting_errors', 'entering_errors')}
    values = [totals['common_corrected'], -totals['common_spoiled'], totals['exiting_errors'], -totals['entering_errors']]
    fig, axis = plt.subplots(figsize=(8, 3.4), constrained_layout=True)
    bars = axis.barh(['共同接受中纠正', '共同接受中误改', '退出接受集合的错误', '新进入接受集合的错误'],
                    values, color=['#00897b', '#c46644', '#00897b', '#c46644'])
    axis.bar_label(bars, labels=[f'{value:+d}' for value in values], padding=4)
    axis.axvline(0, color='#69737d', linewidth=1)
    axis.invert_yaxis()
    axis.set(xlim=(-270, 270), xlabel='对接受错误净减少的贡献（预测事件数）',
             title=f'新增 STL：四项合计 {sum(values):+d}，接受错误反而增加 6 次')
    fig.savefig(assets / 'accepted-error-changes.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    methods = ('MSP', 'Current', 'Selected', 'Original-always', 'Selected-always')
    cost_colors = ['#7c8793', '#235c87', '#00897b', '#b98142', '#7e57a0']
    for (domain, values), axis in zip(cost['domains'].items(), axes):
        means_ms = [values['methods'][method]['1']['mean_ms'] for method in methods]
        bars = axis.barh([display(method) for method in methods], means_ms, color=cost_colors)
        axis.bar_label(bars, fmt='%.2f', padding=3)
        axis.invert_yaxis()
        axis.set(title=DOMAINS[domain], xlabel='单图 CPU 输入至 CPU 决定的平均耗时（ms）',
                 xlim=(0, max(means_ms) * 1.2))
    fig.savefig(assets / 'formal-single-request-cost.png', dpi=160)
    plt.close(fig)


def generate(suffix, output):
    if not output.is_relative_to(BASE / 'analysis'):
        raise ValueError('Comparison evidence must stay in the round15 analysis directory.')
    final_path = BASE / f'analysis/final-{suffix}'
    cost_path = BASE / f'runs/cost-{suffix}'
    evaluation = BASE / f'runs/evaluation-{suffix}'
    final, cost = completed(final_path), completed(cost_path)
    if suffix != '20261124' or final['recipe'] != 'original/risk/average':
        raise ValueError('This explanatory report is scoped to the frozen 20261124 original-auxiliary recipe.')
    audit_root = BASE / f'audits/formal-{suffix}'
    for stage in ('confirmation', 'statistics', 'cost', 'real-replay'):
        if completed(audit_root / stage)['pass'] is not True:
            raise ValueError('Comparison requires the completed independent ' + stage + ' audit.')
    receipt = read_json(BASE / f'audits/delivery-{suffix}/receipt.json')
    if receipt['terminal'] != 'completed' or digest(DOCS / 'results.md') != receipt['report_sha256']:
        raise ValueError('Comparison must explain the completed, unchanged formal report.')
    output.mkdir(parents=True, exist_ok=False)
    assets = DOCS / 'assets'
    assets.mkdir(exist_ok=True)
    bindings = {}
    for path in (Path(__file__), final_path / 'summary.json', final_path / 'manifest.json',
                 cost_path / 'summary.json', cost_path / 'manifest.json', DOCS / 'results.md'):
        bindings[path.relative_to(ROOT).as_posix()] = digest(path)
    for stage in ('confirmation', 'statistics', 'cost', 'real-replay'):
        path = audit_root / stage / 'summary.json'
        bindings[path.relative_to(ROOT).as_posix()] = digest(path)
    rows = [row for domain, values in final['domains'].items() for row in means(domain, values)]
    write_csv(DOCS / 'evidence/method-means.csv', rows)
    lookup = {(r['domain'], r['method'], r['view']): r for r in rows}
    new = final['domains']['stl-new']
    new_current = new['comparisons']['Selected minus Current']
    new_msp = new['comparisons']['Selected minus MSP']['M']
    new_full = new['comparisons']['Selected minus Selected-always']
    lines = ['# 第十五轮结果：是否比原辅助更好', '',
             '**两种新训练的辅助没有胜过原辅助；原辅助参与概率平均提高了分类准确率，但没有稳定降低保留结果的错误。'
             '本轮不满足联合替换标准，继续保留第十四轮现行方案。**', '',
             '原辅助是从随机初始化、用普通交叉熵训练的 ResNet-18。现行方案在主模型错误风险较高时调用它，'
             '辅助仅更新识错评分，分类答案仍由主模型给出。本轮入选方案使用同一辅助与风险调用规则，'
             '调用后将两个模型的十类概率等权平均，允许改变最终分类答案；未调用时保持主答案。', '',
             '本轮实际完成10次新增训练、2,000 epoch，包含6个交叉预测教师、2个困难样本加权辅助和2个轻量辅助，'
             '累计新增训练3.8034小时。两个开发seed筛选12个组合后固定配方，再补齐五组拟合及正式评价，'
             '未为落选的新辅助继续训练后三组。训练方式与开发互补性见[开发比较](development.md)。', '',
             'M 是干净和配对受扰 risk@90 的平均：每个 seed、视图都保留 ceil(0.9N) 张，风险为其中错误数除以接受数。'
             'M 越小越好；pp 表示百分点。分类 accuracy 使用全部图片，与保留90%后的风险分别计算。', '']
    lines += table(['数据', 'MSP 的 M', '原现行方案 M', '入选方案 M', '新−现行', '干净准确率：原→新'],
                   [[DOMAINS[d], f'{100*v["method_M"]["MSP"]["mean"]:.4f}%',
                     f'{100*v["method_M"]["Current"]["mean"]:.4f}%', f'{100*v["method_M"]["Selected"]["mean"]:.4f}%',
                     f'{100*v["comparisons"]["Selected minus Current"]["M"]["mean"]:+.4f} pp',
                     f'{100*lookup[d,"Current","clean"]["accuracy"]:.4f}% → {100*lookup[d,"Selected","clean"]["accuracy"]:.4f}%']
                    for d, v in final['domains'].items()])
    lines += ['新增 STL 为本轮冻结后使用的同来源新样本，共4,458张、4,451个独立近重复组。'
              '历史 CINIC 为65,897张／65,194组，历史 STL 为7,172张／7,152组。'
              '新增 STL 来自官方 train，九个共同类别均保留至少400个独立组；不将其称为新的数据域。', '',
              '![风险与准确率的不同结果](assets/quality-and-accuracy.png)', '']
    lines += table(['新−现行的 M 差', '五组均值 ± 样本SD（pp）', 'seed t95（pp）', '层次 bootstrap95（pp）', '后三组均值（pp）'],
                   [[DOMAINS[d], f'{100*r["mean"]:+.4f} ± {100*r["sd"]:.4f}', interval(r, 't95'),
                     interval(r, 'hierarchical95'), f'{100*r["remaining_mean"]:+.4f}']
                    for d, v in final['domains'].items() for r in [v['comparisons']['Selected minus Current']['M']]])
    lines += ['主要门槛要求新增确认的平均M至少降低0.20 pp，且两种区间上界均小于零；'
              f'实际平均差为{100*new_current["M"]["mean"]:+.4f} pp，未达到。'
              f'相对MSP，新增STL的M降低{-100*new_msp["mean"]:.4f} pp，两种区间均支持改善；相对已经更好的现行辅助，证据不足。'
              '历史CINIC只有层次区间低于零，seed t区间跨零；历史STL平均M退化。', '',
              '新增STL退化seed为142／242／342，改善为442／542。历史CINIC只有442退化；'
              '历史STL的342无变化，其余四组退化。前两组参与过筛选，后三组另外报告；'
              'df=4双侧t95与10,000次seed＋类别内完整组的配对bootstrap均条件于已选配方，不涵盖搜索全过程。', '']
    lines += table(['方法', '新增 STL M', '历史 CINIC M', '历史 STL M'],
                   [[display(m), *[f'{100*v["method_M"][m]["mean"]:.4f}%' for v in final['domains'].values()]]
                    for m in BASELINES])
    lines += ['三成员 Deep Ensemble 用三个成员概率的均值，采用自己的分类答案及错误标签。'
              '完整原辅助与入选辅助始终调用分别使用保持主类别和概率平均的输出规则，不能混用为同一质量对照。'
              'Entropy附表及所有逐seed、视图、条件的指标见[正式全指标](evidence/all-metrics.csv)。', '',
              '![五组正式风险覆盖曲线](assets/formal-risk-coverage.png)', '',
              '以下为五个seed×两个视图的预测事件合计。同一原图被多次评价，合计数不表示相同数量的独立图片。', '']
    correction_rows = []
    migration_rows = []
    for domain, values in final['domains'].items():
        points = [p['Selected'][view] for p in values['points'] for view in VIEWS]
        total = lambda section, key: sum(p[section][key] for p in points)
        corrected, spoiled = total('correction', 'wrong_to_correct'), total('correction', 'correct_to_wrong')
        migration = [total('acceptance_migration', key) for key in
                     ('common_corrected', 'common_spoiled', 'exiting_errors', 'entering_errors', 'net_accepted_error_decrease')]
        if corrected - spoiled != total('correction', 'net_correction') or migration[0] - migration[1] + migration[2] - migration[3] != migration[4]:
            raise ValueError('The explanation does not reconcile actual correction and accepted-error identities.')
        correction_rows.append([DOMAINS[domain], f'{10*values["samples"]:,}', f'{corrected:,}', f'{spoiled:,}',
                                f'{corrected-spoiled:+,}', f'{migration[4]:+,}'])
        migration_rows.append([DOMAINS[domain], *migration])
    lines += table(['数据', '预测事件', '错→对', '对→错', '全样本净纠错', '接受错误净减少'], correction_rows)
    net = new_current['accuracy_mean']
    lines += [f'新增STL平均净纠错比例为{100*net["mean"]:+.4f} pp，seed t95为{interval(net,"t95")} pp，'
              f'层次bootstrap95为{interval(net,"hierarchical95")} pp。'
              f'干净accuracy从{100*lookup["stl-new","Current","clean"]["accuracy"]:.4f}%增至'
              f'{100*lookup["stl-new","Selected","clean"]["accuracy"]:.4f}%，其两种差值区间下界也大于零，分类纠错判据通过。', '']
    lines += table(['数据', '共同接受中纠正', '共同接受中误改', '退出错误', '新进入错误', '净减少'], migration_rows)
    lines += ['接受错误净减少 = 共同接受中的纠正 − 误改 + 退出集合的错误 − 新进入集合的错误。'
              '新增STL为45−46+216−221=−6：全样本净纠错391次，其中大多数在原本风险较高的图片上；'
              '在最终保留的90%里，改对与误改及接受集合变化互相抵消。原接受错误7,482次，新方案7,488次。', '',
              '![接受错误变化分解](assets/accepted-error-changes.png)', '']
    lines += table(['数据', '额外拒绝的正确预测事件', '新接受的正确预测事件'],
                   [[DOMAINS[d], *[sum(p['Selected'][v]['acceptance_migration'][k] for p in values['points'] for v in VIEWS)
                                   for k in ('additional_rejected_correct', 'newly_accepted_correct')]]
                    for d, values in final['domains'].items()])
    lines += table(['数据', '高置信主错误固定分母', '被调用', '被纠正', '仍接受错误'],
                   [[DOMAINS[d], *[sum(p['Selected'][v]['high_confidence_error'][k] for p in values['points'] for v in VIEWS)
                                   for k in ('denominator', 'called', 'corrected', 'accepted_wrong_at_90')]]
                    for d, values in final['domains'].items()])
    lines += ['高置信主错误固定为主模型MSP≥99%且分类错误。风险门控与预定原型探查均未调用这些错误，'
              '本轮没有缩小这部分盲区；校准和筛选的原型探查调用也为零，没有降低阈值追加搜索。', '']
    gate_rows = []
    complementary_rows = []
    for domain, values in final['domains'].items():
        for view in VIEWS:
            points = [p['Selected'][view] for p in values['points']]
            gate_rows.append([f'{DOMAINS[domain]}／{VIEWS[view]}',
                              *[f'{100*average(points,"gate",key):.2f}%' for key in
                                ('call_rate', 'probe_call_rate', 'called_main_error_rate', 'main_errors_called_fraction')]])
            for subset, label in (('called', '调用子集'), ('not_called', '未调用子集')):
                rows_in_subset = [p['complementarity'][subset] for p in points]
                complementary_rows.append([f'{DOMAINS[domain]}／{VIEWS[view]}／{label}',
                    *[f'{100*np.mean([p[key] for p in rows_in_subset]):.2f}%' for key in
                      ('disagreement_rate', 'common_error_rate', 'aux_correct_given_main_wrong', 'aux_wrong_given_main_correct')]])
    lines += table(['数据／视图', '实际调用率', '探查调用率', '被调用中主错误比例', '主错误被调用比例'], gate_rows)
    lines += ['调用率为各seed的实测比例均值。开发的25%上限用于冻结阈值，域外实际调用率可以不同；'
              '正式计时使用这些真实调用，离线精确25%配额消融仅作信号比较。', '']
    lines += table(['数据／视图／子集', '主辅分歧率', '主辅共同错误率', '主错时辅助正确', '主对时辅助错误'], complementary_rows)
    lines += ['互补性只看两个原分类器的答案，不将概率平均后的结果当作辅助答案。'
              '比例为五seed等权平均；条件概率的分母分别为该子集中的主错误与主正确数量。', '']
    lines += table(['数据／视图', '原→新识错AUROC', '原→新识错AP', '原→新AURC', '原→新分类ECE15', '原→新识错ECE15'],
                   [[f'{DOMAINS[d]}／{VIEWS[v]}', *[f'{lookup[d,"Current",v][k]:.4f} → {lookup[d,"Selected",v][k]:.4f}'
                      for k in ('error_auroc', 'error_ap', 'aurc', 'classification_ece15', 'error_calibration_ece15')]]
                    for d in final['domains'] for v in VIEWS])
    lines += ['识错AUROC／AP衡量对实际最终错误的区分，分类答案改变后正例也会改变；两方案的AUROC不使用同一错误标签。'
              '两类概率的ECE15、NLL、Brier及risk@80／95的五组均值见[均值指标表](evidence/method-means.csv)，'
              '逐图接受整数、混淆矩阵和完整曲线留在正式本地产物。', '']
    diagnostics = []
    for domain, groups in final['diagnostics'].items():
        current = float(np.mean([p['Current']['clean']['risk_at_90'] for p in groups]))
        selected = float(np.mean([p[final['recipe']]['clean']['risk_at_90'] for p in groups]))
        diagnostics.append([domain, f'{100*current:.4f}%', f'{100*selected:.4f}%', f'{100*(selected-current):+.4f}',
                            f'{100*np.mean([p["Current"]["clean"]["accuracy"] for p in groups]):.4f}%',
                            f'{100*np.mean([p[final["recipe"]]["clean"]["accuracy"] for p in groups]):.4f}%'])
    lines += table(['CIFAR 条件', '原risk@90', '新risk@90', '差（pp）', '原accuracy', '新accuracy'], diagnostics)
    lines += ['CIFAR-10-C的12个条件共享10,000张CIFAR-10 test原图，官方受扰视图每条件只统计一次。'
              'risk@90为6条件改善、1相同、5退化；accuracy在12条件均提高。干净CIFAR-10准确率94.728%→95.258%。', '']
    cost_rows = []
    for domain, values in cost['domains'].items():
        for batch in ('1', '128'):
            current, selected = (values['methods'][m][batch] for m in ('Current', 'Selected'))
            comp = values['comparisons'][batch]
            cost_rows.append([f'{DOMAINS[domain]}／{batch}', f'{current["mean_ms"]:.4f} → {selected["mean_ms"]:.4f}',
                              f'{current["mean_seed_p95_ms"]:.4f} → {selected["mean_seed_p95_ms"]:.4f}',
                              interval(comp, 'relative_current_mean_increase95'), interval(comp, 'relative_current_p95_increase95'),
                              f'{100*comp["relative_original_mean_saving"]:.2f}%', interval(comp, 'relative_original_mean_saving95')])
    lines += table(['数据／batch', '原→新平均ms', '原→新P95 ms', '平均增幅95（%）', 'P95增幅95（%）', '对原全调用节省', '节省95（%）'], cost_rows)
    lines += ['![正式单图端到端成本](assets/formal-single-request-cost.png)', '']
    lines += [f'正式成本判据：**{"通过" if cost["cost_pass"] else "未通过"}**。'
              '两域各固定1,024个分层且独立组原图，五组各两个先后新进程、每进程五块；'
              'batch1按单请求、batch128按整批请求统计，从已解码CPU输入到CPU最终分类与接受决定，包含真实辅助前向和概率平均。'
              '各seed内P95均值为判据，合并P95另列；未知慢请求保留。'
              '全方法耗时、吞吐、实际调用率、共享常驻和峰值显存见[成本明细](evidence/all-costs.csv)。'
              '共享常驻显存来自共同加载模型的交错进程，不作为每方法独立部署显存。', '',
              '相对相同辅助、相同概率平均输出的始终调用方案，'
              f'新增STL的M高{100*new_full["M"]["mean"]:.4f} pp，两种区间上界分别'
              f'{100*new_full["M"]["t95"][1]:.4f}／{100*new_full["M"]["hierarchical95"][1]:.4f} pp；'
              f'干净risk@90高{100*new_full["clean"]["mean"]:.4f} pp，上界'
              f'{100*new_full["clean"]["t95"][1]:.4f}／{100*new_full["clean"]["hierarchical95"][1]:.4f} pp，'
              '均超过预定质量保持门槛。三域质量保持均未通过。', '',
              '**建议保留现行辅助方案。** 新辅助训练方式的负结果只覆盖两个开发seed和本轮固定设置；'
              '入选方案的分类纠错有效，但主要保留质量与质量保持未达标，成本结论另外报告。'
              '来源、训练、拟合、评分、统计、真实输入重放与成本独立审计均保留，最终归档另由两遍全文件SHA-256核验确认。', '',
              '[自动正式报告](results.md) · [开发辅助对比](development.md) · [审计](review.md) · [执行与恢复](execution.md)', '']
    (DOCS / 'comparison.md').write_text('\n'.join(lines), encoding='utf-8')
    compact = {'schema': 'round15-compact-comparison-v1', 'generated_at': now(), 'recipe': final['recipe'],
               'verdict': final['verdict'], 'cost_pass': cost['cost_pass'], 'source_sha256': bindings,
               'domains': {d: {k: values[k] for k in ('samples', 'independent_groups', 'method_M', 'comparisons')}
                           for d, values in final['domains'].items()}, 'cost': cost,
               'classification_correction_totals': correction_rows, 'accepted_error_changes': migration_rows,
               'statistical_scope': 'five seeds; conditional on selected recipe; first two used for screening',
               'full_summary_local_only': 'outputs/experiments/round15/analysis/final-' + suffix + '/summary.json'}
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        matplotlib.font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = FontProperties(fname=font).get_name()
    plt.rcParams.update({'font.size': 9, 'axes.unicode_minus': False})
    quality_figures(final, cost, evaluation, assets, bindings)
    compact['source_sha256'] = bindings
    write_json(DOCS / 'evidence/comparison-summary.json', compact)
    public = [DOCS / 'comparison.md', DOCS / 'evidence/method-means.csv', DOCS / 'evidence/comparison-summary.json',
              *[assets / name for name in ('quality-and-accuracy.png', 'formal-risk-coverage.png', 'accepted-error-changes.png',
                                          'formal-single-request-cost.png')]]
    manifest = {'schema': 'round15-comparison-publication-binding-v1', 'created_at': now(), 'source_sha256': bindings,
                'files': {path.relative_to(DOCS).as_posix(): {'bytes': path.stat().st_size, 'sha256': digest(path)} for path in public},
                'report_matches_actual_output_labels': True, 'accepted_error_identity_reconciled': True,
                'formal_results_unchanged': digest(DOCS / 'results.md') == receipt['report_sha256'],
                'new_training': False, 'new_scoring': False, 'new_timing': False, 'new_bootstrap': False}
    write_json(DOCS / 'comparison-binding.json', manifest)
    write_json(output / 'summary.json', manifest)
    (output / 'source.py').write_bytes(Path(__file__).read_bytes())
    print({'pass': True, 'mean_metric_rows': len(rows), 'public_files': len(public), 'output': str(output)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suffix', default='20261124')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    generate(args.suffix, args.output.resolve())
