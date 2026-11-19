"""Append round12 entries without changing any of the prior 144 registrations."""

from datetime import datetime
from pathlib import Path

from scripts.organize_experiments import read, write


ROOT = Path(__file__).absolute().parents[1]
RUN = 'outputs/experiments/round12/runs/independent-confirmation-20261119'
VERIFY = 'outputs/experiments/round12/audits/verification-20261119'
HISTORY = 'outputs/experiments/round12/history/engineering-review-20261119'
ANALYSIS = 'outputs/experiments/round12/analysis/final-20261119'
FINAL = 'outputs/experiments/round12/audits/delivery-20261119'


def register():
    registry = read(ROOT / 'docs/experiments/runs.json')
    before = read(ROOT / HISTORY / 'registry-before.json')
    if registry['runs'][:144] != before['runs'] or registry['relocations'] != before['relocations']:
        raise ValueError('Existing registry rows or recovery mappings changed.')
    details = [
        ('independent-confirmation-round12-20261119', RUN, 'summary.json', '报告采用', '完成，独立质量通过且成本已测',
         '69,373张原图，冻结R1-43及44复验；无新训练或LR拟合，125,280调用成本'),
        ('round12-selection-audit-20261119', 'outputs/experiments/round12/audits/selection-20261119', 'audit.json', '报告采用', '完成',
         '官方原包源像素、74,000旧图重叠排除、内部近重复组独立核验'),
        ('round12-quality-audit-20261119', 'outputs/experiments/round12/audits/quality-20261119', 'audit.json', '报告采用', '完成',
         '三个原LR不重新拟合，585指标、集合与全部2,000配对bootstrap复算'),
        ('round12-cost-audit-20261119', 'outputs/experiments/round12/audits/cost-20261119', 'audit.json', '报告采用', '完成',
         '四进程来源、125,280调用、84汇总字段、配对成员与顺序核验'),
        ('round12-analysis-20261119', ANALYSIS, 'analysis.json', '报告采用', '完成',
         '全部固定解释集合、完整案例与统计图；没有用于选择或调参'),
        ('round12-engineering-source-history', HISTORY, 'sources-before.json', '历史及失败保留', '完成',
         '评分后工程前旧源码快照、旧144登记及复核发现；原摘要未覆盖'),
        ('round12-command-verification-20261119', VERIFY, 'confirm-command.json', '验证保留', '完成',
         '实际阶段命令和原日志；计时外层空日志记录失败另保存，未重复测量'),
        ('round12-delivery-verification-20261119', FINAL, 'delivery-verification.json', '报告采用', '完成',
         '独立案例像素复算、历史保护摘要、完整测试／依赖及本地链接核验'),
    ]
    if len(registry['runs']) != 144:
        raise FileExistsError('Round12 registry append has already run.')
    for name, path, entry, usage, completion, notes in details:
        if not (ROOT / path).exists():
            raise ValueError('A registered round12 evidence directory does not exist.')
        registry['runs'].append({'name': name, 'path': path, 'phase': '第十二轮冻结R1独立确认',
            'role': notes, 'usage': usage, 'completion': completion, 'entry': path + '/' + entry,
            'report': 'docs/experiments/round12/results.md', 'artifact_integrity': '阶段receipt、原始manifest或独立SHA绑定，最终核验见交付清单',
            'last_event': 'completed' if path == RUN else 'audit_or_analysis_completed', 'notes': notes,
            'experiment_id': 'round12', 'logical_path': path, 'current_path': path,
            'current_entry': path + '/' + entry, 'current_report': 'docs/experiments/round12/results.md',
            'migration_status': 'new_grouped_entity'})
    registry['updated_at'] = datetime.now().astimezone().isoformat()
    registry['round12_status'] = '独立CINIC指标与复验通过；冻结预测不变，成本完整测量，Demo和课程包未升级'
    write(ROOT / 'docs/experiments/runs.json', registry)
    lines = ['# 第十二轮实验索引', '', '[全部实验](../README.md) · [固定计划](plan.md) · [结果](results.md) · [复核](review.md)', '',
        '冻结第十一轮Policy模型与阈值，只做一次独立CINIC确认和通过后的成本测量。原失败／模型／协议保留，源代码工程修订另存版本。', '',
        '| 运行 | 状态 | 当前实体 |', '| --- | --- | --- |']
    for name, path, entry, usage, completion, notes in details:
        lines.append(f'| {name} | {usage}；{completion} | [入口](../../../{path}/{entry}) |')
    lines += ['', '完整机器登记与旧144项／279恢复映射见[runs.json](../runs.json)。没有新增实体迁移，当前共152项登记。', '']
    (ROOT / 'docs/experiments/round12/README.md').write_text('\n'.join(lines), encoding='utf-8')
    print({'registry_rows': len(registry['runs']), 'relocations_preserved': len(registry['relocations'])})


if __name__ == '__main__':
    register()
