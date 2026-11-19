"""Preserve 132 historical registry rows and append verified round11 evidence."""

import os
from pathlib import Path

from scripts.organize_experiments import read, write


ROOT = Path(__file__).absolute().parents[1]


DETAILS = {
    'independent-model-round11-20261119': ('完成，CINIC输入模式失败后结束', '报告采用', '24次固定LR，内部三阶段通过；官方灰度输入失败，无独立评分或计时'),
    'round11-pre-policy-audit': ('完成', '验证保留', 'Fit前置独立复算20个LR，未访问后续分区'),
    'round11-source-revision-audit': ('完成，由最终复核补充', '历史验证保留', '修正后Fit和Policy额外复核；执行源码与当前源码分开记录'),
    'round11-final-statistics': ('完成', '验证保留', '失败目录封存前完整复算已执行阶段，未重复训练'),
    'round11-completed-run-audit': ('完成', '报告采用', '封存manifest、336000特征、24LR、Check2000bootstrap核验；原阶段无收据限制保留'),
    'round11-cinic-source-failure': ('完成，确认输入失败解释', '报告采用', '官方包687544992字节和MD5通过，70000张ImageNet中110灰度；无确认预测'),
    'round11-analysis-final': ('完成', '报告采用', '固定解释集合及2957条案例记录、两张统计图；未调参'),
    'directory-migration-20261119-v2': ('完成', '报告采用', '177实体2384文件迁移字节一致，132登记和98原映射保留'),
    'compatibility-final-20261119': ('完成', '报告采用', '主实验和B3各130000回放一致；九/十轮及Demo六图18次通过'),
    'compatibility-20261119': ('四个回放完成，Demo案例路径查找失败', '失败保留', '四个回放退出0；Demo原图位置误判，后续新目录核验通过'),
    'compatibility-demo-20261119': ('完成', '验证保留', '首次Demo补核验，按原图SHA定位六图18次；概率完全一致'),
    'directory-migration-20261119': ('准备失败，未移动文件', '失败保留', '首次清单report:null引起准备失败，保留登记及来源快照'),
}


def register():
    registry = read(ROOT / 'docs/experiments/runs.json')
    before = read(ROOT / 'outputs/experiments/shared/audits/directory-migration-20261119-v2/registry-before.json')
    for index, old in enumerate(before['runs']):
        row = registry['runs'][index]
        if row['name'] != old['name'] or any(row[key] != value for key, value in old.items()):
            raise ValueError('A preexisting registry row changed during delivery.')
    assert registry['relocations'][:98] == before['relocations']
    for row in registry['runs'][132:]:
        completion, usage, notes = DETAILS[row['name']]
        row.update(completion=completion, usage=usage, notes=notes,
                   phase='第十一轮独立模型识错' if row['experiment_id'] == 'round11' else '第十一轮目录迁移与兼容',
                   artifact_integrity='逐文件manifest或摘要绑定；实际验证见最终交付清单')
    registry['round11_status'] = 'Fit、Policy、Check通过，CINIC输入模式失败；独立质量未确认，不重开确认'
    write(ROOT / 'docs/experiments/runs.json', registry)
    ids = ['baseline', 'main', *(f'round{i:02d}' for i in range(1, 12)), 'b3-ensemble', 'diagnostics', 'cost', 'shared']
    for eid in ids:
        folder = ROOT / 'docs/experiments' / eid
        lines = [f'# {eid} 实验索引', '',
                 '[全部实验](../README.md) · [计划](plan.md) · [结果](results.md) · [复核](review.md)', '',
                 '原时间戳名、冻结来源和失败状态保留。旧逻辑路径＋预期SHA-256由统一解析器校验，当前位置见下表。', '',
                 '| 运行 | 状态 | 当前实体 |', '| --- | --- | --- |']
        for row in registry['runs']:
            if row.get('experiment_id') != eid:
                continue
            target = Path(os.path.relpath(ROOT / row['current_entry'], folder)).as_posix()
            lines.append(f"| {row['name']} | {row['usage']}；{row['completion']} | [入口]({target}) |")
        extra = sorted(p for p in folder.rglob('*.md') if p.name not in ('README.md', 'plan.md', 'results.md', 'review.md'))
        if extra:
            lines += ['', '补充文档：', ''] + [f'- [{p.name}]({p.relative_to(folder).as_posix()})' for p in extra]
        (folder / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('Registry UTF-8 labels repaired; original 132 rows/98 maps preserved.', len(registry['runs']), len(registry['relocations']))


if __name__ == '__main__':
    register()
