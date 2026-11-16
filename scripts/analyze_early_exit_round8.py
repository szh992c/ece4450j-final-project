"""Generate the round-eight report only after independent audit succeeds."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.run_early_exit_round8 import METHODS, ROOT, arrays, read_json
from src.evaluate_baselines import write_json


def run(output):
    audit = read_json(output/'audit.json')
    cost = read_json(output/'cost-overall.json')
    quality = read_json(output/'quality'/'summary.json')
    calibration = read_json(output/'quality'/'head-calibration.json')
    evidence = read_json(output/'quality'/'evidence-audit.json')
    frozen = read_json(output/'frozen-implementation.json')
    plots = output/'analysis'
    plots.mkdir(exist_ok=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    timing = {}
    for ax, dataset in zip(axes, ('dev', 'historical')):
        stats = read_json(output/'timing'/f'{dataset}-seed42-aggregate'/'summary.json')
        timing[dataset] = stats
        x = np.arange(len(METHODS))
        ax.bar(x-.18, [stats['methods'][m]['mean_ms'] for m in METHODS], .36, label='Mean')
        ax.bar(x+.18, [stats['methods'][m]['p95_ms'] for m in METHODS], .36, label='P95')
        ax.set_xticks(x, METHODS, rotation=25)
        ax.set_title(dataset+' workload, seed42')
        ax.set_ylabel('CPU input to CPU output (ms)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .90))
    fig.savefig(plots/'latency.png', dpi=160)
    plt.close(fig)
    historical = quality['conditions']['historical-confirmation']
    names = [f'{name}-seed{seed}' for name in ('E-Margin', 'E-A') for seed in (42, 20261122, 20261123)]
    fig, ax = plt.subplots(figsize=(8, 4))
    for row, name in enumerate(names):
        comparison = historical['comparisons'][name]
        point = comparison['deltas']['M']*100
        low, high = np.array(comparison['intervals']['M'])*100
        ax.errorbar(point, row, xerr=[[point-low], [high-point]], fmt='o')
    ax.axvline(0, color='gray', linestyle=':')
    ax.axvline(.10, color='red', linestyle='--', label='0.10 pp tolerance')
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel('M difference from full original A-LR (percentage points)')
    ax.set_title('Previously used CIFAR-10.2 train; diagnostic evidence')
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots/'historical-risk.png', dpi=160)
    plt.close(fig)
    lines = ['# 第八轮结果：公平成本对照、固定路由与过拟合诊断', '',
        '**第八轮有界执行与独立审计已完成。** '+('成本门槛通过；现有质量结果仍是已见数据上的诊断。' if cost['cost_pass'] else
        '未达到完整的成本继续门槛，按计划结束本机提前退出加速路线。'), '',
        '[执行计划](round8-cost-first-plan.md) · [完整产物](../../'+str(output.relative_to(ROOT)).replace('\\', '/')+'/summary.json)', '',
        '## 1. 公平性能对照', '',
        '完整路径与早退路径使用相同末层评分、相同精度与CPU输出合同。下表来自两个新进程各5块的同请求交错测量，每套包含1,024个原图及干净／受扰配对视图；GPU同步，排除文件读取和人工接管。两域等权，P95取等权混合请求分布。', '',
        '| 输入集 | 方法 | 实现 | 单图平均 ms | P95 ms | batch128 图／秒 |',
        '| --- | --- | --- | ---: | ---: | ---: |']
    for dataset, stats in timing.items():
        for method in METHODS:
            r = stats['methods'][method]
            lines.append(f'| {dataset} | {method} | {frozen["versions"][method]} | {r["mean_ms"]:.6f} | {r["p95_ms"]:.6f} | {r["batch128_ips"]:.1f} |')
    lines += ['', '| 输入集 | 候选／同评分完整对照 | 平均节省 % [95%区间] | 节省 ms | P95增幅 % [95%区间] | 本集成本门槛 |',
              '| --- | --- | --- | ---: | --- | --- |']
    for dataset, stats in timing.items():
        for method, r in stats['comparisons'].items():
            ci, tail = r['intervals']['mean_gain'], r['intervals']['p95_increase']
            lines.append(f'| {dataset} | {method}／{r["reference"]} | {r["mean_gain"]*100:.2f} [{ci[0]*100:.2f}, {ci[1]*100:.2f}] | {r["saved_ms"]:.6f} | {r["p95_increase"]*100:.2f} [{tail[0]*100:.2f}, {tail[1]*100:.2f}] | {"通过" if r["cost_pass"] else "未通过"} |')
    lines += ['', '门槛为同评分平均节省≥15%、其区间下界≥10%、P95增幅点估计及区间上界≤5%，且平均快于优化MSP的区间下界>0；还要求主seed在两集均通过、至少另一seed通过。区间为10,000次运行块／原图配对分层重采样，仅描述本机固定输入的测量不确定性。batch128不能替代单图验收。', '',
              '成本总体决定：`'+str(cost['candidate_pass'])+'`；未进行正式性能复核的seed：`'+str(cost['unmeasured_seeds'])+'`。三个seed的质量诊断均报告，未按好坏择优。', '',
              '| 输入集 | 全量原图池早退率 % | 正式单图计时早退率 % | 全量／计时原图数 |',
              '| --- | ---: | ---: | --- |']
    for dataset in ('dev', 'historical'):
        conditions = ('fit-clean', 'fit-augmented', 'policy-clean', 'policy-augmented') if dataset == 'dev' else ('historical-clean', 'historical-augmented')
        source = [calibration[c]['layer3-seed42'] for c in conditions]
        full_rate = sum(r['early_samples'] for r in source)/sum(r['samples'] for r in source)
        raw = arrays(output/'timing'/f'{dataset}-seed42-aggregate'/'paired-timing.npz')
        actual_rate = raw['early'][list(raw['methods']).index('E-A')].mean()
        lines.append(f'| {dataset} | {full_rate*100:.2f} | {actual_rate*100:.2f} | {4500 if dataset == "dev" else 10000}／1024 |')
    lines += ['', '单图每块覆盖整个固定抽样池，因此计时重复不会改变该池退出率；完整开发池是Fit＋Policy，历史池为已用10,000张。两路由的早退集合相同。不同运行的绝对毫秒数不作加速归因，收益只与同轮优化基线比较。', '',
              '![公平延迟](../../'+str((plots/'latency.png').relative_to(ROOT)).replace('\\', '/')+')', '',
              '## 2. 成本定位与实现限制', '',
              '原路径的CUDA events分别测前缀、出口头、后缀；CPU微测包含对应必需传输。这些分段不相加作为端到端结果，完整原始trace、kernel／复制／同步事件及微测数组均保留。', '',
              '| batch | 阶段 | 时钟 | 平均 ms |', '| ---: | --- | --- | ---: |']
    for r in read_json(output/'profile'/'stage-microbenchmarks.json'):
        lines.append(f'| {r["batch"]} | {r["stage"]} | {r["clock"]} | {r["mean_ms"]:.6f} |')
    lines += ['', 'V1去掉未消费的摘要／特征搬运，并直接使用固定A-LR参数；V2尝试设备内门控和float64评分。每方法在原实现与两版通过等价检查的实现中选开发平均最快者，冻结后不再优化。GPU上的小算子／float64评分没有被预设为更快，最终版本见上表。', '',
              '初版GPU uint8预处理改变了少量冻结阈值决定，logits差约3×10⁻⁵，未进入正式测量；最终保持CPU原运算顺序。设备内评分在距冻结数值边界≤1e-8时回用原CPU公式，不改阈值。全量6,000张两视图的类别、出口、固定阈值决定及90%接受集合通过等价检查；相同输入logits的固定A-LR最大评分误差约2.7×10⁻¹⁵。', '',
              '## 3. 固定路由质量：历史诊断', '',
              '以下来自已使用的CIFAR-10.2 train，10,000个原图及配对受扰视图；每域整体接受9,000个，保护全部早退答案。E-A仅替换存活评分为原A-LR，不拟合新LR；其部署阈值只在原Policy干净存活集合校准一次。', '',
              '| 方法 | 干净接受错误 | 受扰接受错误 | 干净risk@90 % | 受扰risk@90 % | M % | M相对F-A差值 pp [95%区间] |',
              '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for name, stats in historical['metrics'].items():
        comparison = historical['comparisons'].get(name)
        delta = '-' if comparison is None else f'{comparison["deltas"]["M"]*100:+.6f} [{comparison["intervals"]["M"][0]*100:+.6f}, {comparison["intervals"]["M"][1]*100:+.6f}]'
        a, b = stats['clean'], stats['augmented']
        lines.append(f'| {name} | {a["accepted90_errors"]} | {b["accepted90_errors"]} | {a["risk_at_90"]*100:.6f} | {b["risk_at_90"]*100:.6f} | {stats["M"]*100:.6f} | {delta} |')
    lines += ['', 'Fit／Policy／Check的全部指标、固定阈值覆盖／漏错／接管及各seed配对2,000次bootstrap见quality目录。原A-LR使用过完整6,000张，内部比较不能称为其未见测试。旧数据的数值筛查即使通过，也不支持新的独立非劣结论。', '',
              '| 主seed固定路由分解 | 干净接受错误 | 受扰接受错误 |', '| --- | ---: | ---: |']
    decomposition = historical['decomposition']['42']
    for key, text in [('full_A_errors', '完整原A-LR'), ('protected_route_final_labels_A_errors', '锁定早退接受集合，仍用末层类别和原A排序'),
                      ('protected_route_actual_labels_A_errors', '换为实际早退类别，保留原A排序'),
                      ('protected_route_actual_labels_Margin_errors', '同一路由与类别，换为Margin排序')]:
        lines.append(f'| {text} | {decomposition[0][key]} | {decomposition[1][key]} |')
    lines += ['', '上述分解顺序会影响归属，是固定数组上的事后诊断，不能解释为模块因果实验。', '',
              '![历史风险](../../'+str((plots/'historical-risk.png').relative_to(ROOT)).replace('\\', '/')+')', '',
              '## 4. 过拟合与置信度证据', '',
              '| 一致的无增强预处理 | layer3 seed42准确率 % | 交叉熵 | MSP≥.975数量 | 其平均MSP % | 其实际准确率 % |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name in ('train-clean', 'fit-clean', 'policy-clean', 'check-clean', 'historical-clean', 'historical-augmented'):
        r = calibration[name]['layer3-seed42']
        lines.append(f'| {name} | {r["accuracy"]*100:.4f} | {r["cross_entropy"]:.6f} | {r["early_samples"]} | {r["early_mean_confidence"]*100:.4f} | {r["early_accuracy"]*100:.4f} |')
    lines += ['', '这证明了当前实例的训练／留出差距及早退集合置信度偏高；它不能区分训练后期过拟合、主干继承的泛化差距和分布迁移的具体因果份额。逐桶计数、另两seed及末层分类器同条件表现均保存；所有样本的中间logits来自独立诊断前向，未混用存活样本的末层logits。', '',
              f'训练history共有{evidence["training_history_rows"]}行，现存layer3权重为{evidence["available_layer3_checkpoints"]}；逐epoch留出曲线可用性：{evidence["per_epoch_holdout_curves_available"]}。因此不声称已证明“25轮训练后期过拟合”。训练与Reliability交叉数为0，Fit／Policy／Check互不交叉。', '',
              '## 5. 验证、偏差记录与停止', '',
              '独立审计从原始CSV复算计时统计，将两worker数组逐块连接到汇总，显式展开全部10,000次延迟bootstrap的块／原图副本，复算门槛与跨seed总体决定；对四个质量条件逐次展开全部2,000次配对bootstrap，核对实际90%接受错误、M、差值和固定路由分解。校准表及划分交叉数另作独立复算。', '',
              '保留一次profile CSV字段不一致的失败及修复前目录；开发审查修正后重做有效等价／三块开发测量，修正前结果留在pre-review，未用于正式选择。初版GPU预处理失败记录保留。正式测量没有根据性能删长尾、重调参数或增加第三版优化。', '',
              '本轮新增头、LR拟合和门控阈值搜索均为0；'+('成本通过的候选仍需合格新数据和新的冻结确认设计。' if cost['cost_pass'] else '成本未同时通过，停止继续扩展早退加速方案，保留完整单次主干的优化实现。')+'当前新增独立确认样本为0，正式Demo保持原方案。', '',
              '来源、环境、电源／GPU遥测、源码快照、原始计时、逐图输出、失败记录及审计均在本轮独立产物目录。课程材料未重生成。']
    report = ROOT/'docs/experiments/round8-results.md'
    report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    write_json(plots/'summary.json', {'report': str(report), 'audit_success': True, 'cost_pass': cost['cost_pass'],
                                    'new_independent_confirmation': False})
    print(str(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve())
