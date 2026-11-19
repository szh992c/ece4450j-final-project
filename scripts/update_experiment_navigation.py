"""Rebase editable document links after byte-verified migration; preserve snapshots."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import re
from urllib.parse import unquote

from scripts.organize_experiments import IDS, read, sha, translate, write


ROOT = Path(__file__).absolute().parents[1]
MIGRATION = ROOT / 'outputs/experiments/shared/audits/directory-migration-20261119-v2'
LINK = re.compile(r'(!?\[[^\]\n]*\]\()([^\n)]*)(\))')


def actual_mapping(plan, target):
    try:
        relative = target.absolute().relative_to(ROOT).as_posix()
    except ValueError:
        return target
    moved = translate(relative, plan['moves'])
    # Historical course aliases remain in their prior archive, as requested.
    if not (ROOT / moved).exists():
        before = read(MIGRATION / 'registry-before.json')
        candidates = [(m['Source'].replace('\\', '/'), m['Destination'].replace('\\', '/'))
                      for m in before['relocations'] if relative == m['Source'].replace('\\', '/')
                      or relative.startswith(m['Source'].replace('\\', '/') + '/')]
        if candidates:
            old, new = max(candidates, key=lambda m: len(m[0]))
            moved = translate(new + relative[len(old):], plan['moves'])
    return ROOT / moved


def rebase_links(content, old_path, new_path, plan):
    def change(match):
        text = match[2].strip()
        if not text or text.startswith(('#', 'http:', 'https:', 'mailto:', 'app:', 'plugin:')):
            return match[0]
        title = ''
        if text.startswith('<') and '>' in text:
            end = text.index('>')
            path_text, title = text[1:end], text[end + 1:]
        else:
            split = re.split(r'\s+["\']', text, maxsplit=1)
            path_text = split[0]
            title = text[len(path_text):]
        path_part, separator, anchor = path_text.partition('#')
        target = Path(os.path.abspath(old_path.parent / unquote(path_part)))
        if not target.is_relative_to(ROOT):
            return match[0]
        target = actual_mapping(plan, target)
        relative = Path(os.path.relpath(target, new_path.parent)).as_posix()
        if separator:
            relative += '#' + anchor
        if ' ' in relative:
            relative = '<' + relative + '>'
        return match[1] + relative + title + match[3]
    return LINK.sub(change, content)


def refresh():
    plan = read(MIGRATION / 'migration-plan.json')
    doc_moves = {m['source']: m['destination'] for m in plan['moves'] if m['category'] == 'documentation'}
    revisions = []
    moved_new = {ROOT / path for path in doc_moves.values()}
    for old_name, new_name in doc_moves.items():
        old, new = ROOT / old_name, ROOT / new_name
        text = (ROOT / plan['snapshots'][old_name]['snapshot']).read_text(encoding='utf-8')
        updated = rebase_links(text, old, new, plan)
        if updated != text:
            before = sha(new)
            new.write_text(updated, encoding='utf-8')
            revisions.append({'logical_path': old_name, 'current_path': new_name,
                              'before_sha256': before, 'after_sha256': sha(new),
                              'purpose': 'relative links point at grouped physical locations',
                              'original_snapshot': plan['snapshots'][old_name]['snapshot']})
    for path in [ROOT / 'README.md', *(ROOT / 'docs').rglob('*.md'), ROOT / 'src/README.md', ROOT / 'scripts/README.md']:
        if path.is_relative_to(ROOT / 'docs/course/_archive'):
            continue
        if path in moved_new or path.relative_to(ROOT).as_posix() in doc_moves:
            continue
        original = plan['snapshots'].get(path.relative_to(ROOT).as_posix())
        text = (ROOT / original['snapshot']).read_text(encoding='utf-8') if original else path.read_text(encoding='utf-8')
        updated = rebase_links(text, path, path, plan)
        if updated != text:
            before = sha(path)
            path.write_text(updated, encoding='utf-8')
            revisions.append({'current_path': path.relative_to(ROOT).as_posix(), 'before_sha256': before,
                              'after_sha256': sha(path), 'purpose': 'grouped document navigation',
                              'original_snapshot': plan['snapshots'].get(path.relative_to(ROOT).as_posix(), {}).get('snapshot')})
    write(MIGRATION / 'navigation-revisions.json', {'created_at': datetime.now().astimezone().isoformat(),
        'original_migration_bytes_verified_before_revision': True, 'revisions': revisions})
    registry = read(ROOT / 'docs/experiments/runs.json')
    for eid in IDS:
        doc = ROOT / 'docs/experiments' / eid
        doc.mkdir(parents=True, exist_ok=True)
        (ROOT / 'outputs/experiments' / eid).mkdir(parents=True, exist_ok=True)
        for name in ('runs', 'audits', 'analysis', 'history'):
            (ROOT / 'outputs/experiments' / eid / name).mkdir(exist_ok=True)
        for name in ('plan.md', 'results.md', 'review.md'):
            if not (doc / name).exists() and not (eid == 'round11' and name in ('results.md', 'review.md')):
                (doc / name).write_text(f'# {eid}：{name[:-3]}\n\n2026-11-19整理索引。原登记没有单独的{name}文档；未补造历史计划、结果或独立评审。已有证据请从[本实验索引](README.md)进入，按各运行当时状态解释。\n', encoding='utf-8')
        lines = [f'# {eid} 实验索引', '', '[全部实验](../README.md) · [计划](plan.md) · [结果](results.md) · [复核](review.md)', '',
                 '原时间戳名称与运行内部结构保留。旧逻辑路径由兼容链接访问，冻结来源由逻辑路径和预期SHA-256校验。报告采用表示复现来源；历史、失败及缺证据状态保留。', '',
                 '| 运行 | 状态 | 当前实体 |', '| --- | --- | --- |']
        for row in registry['runs']:
            if row.get('experiment_id') == eid:
                entry = row.get('current_entry') or row['current_path']
                destination = Path(os.path.relpath(ROOT / entry, doc)).as_posix()
                lines.append(f"| {row['name']} | {row['usage']}；{row['completion']} | [入口]({destination}) |")
        extra = sorted(p for p in doc.rglob('*.md') if p.name not in ('README.md', 'plan.md', 'results.md', 'review.md'))
        if extra:
            lines += ['', '补充文档：', ''] + [f'- [{p.name}]({p.relative_to(doc).as_posix()})' for p in extra]
        (doc / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Rebased {len(revisions)} editable documents; original frozen snapshots retained.')


def check_links(output):
    excluded = {ROOT / m['source'] for m in read(MIGRATION / 'migration-plan.json')['moves'] if m['category'] == 'documentation'}
    checked, missing = [], []
    for path in [ROOT / 'README.md', *(ROOT / 'docs').rglob('*.md'), ROOT / 'src/README.md', ROOT / 'scripts/README.md']:
        if path in excluded or path.is_relative_to(ROOT / 'docs/course/_archive'):
            continue
        for match in LINK.finditer(path.read_text(encoding='utf-8')):
            text = match[2].strip()
            if text.startswith(('#', 'http:', 'https:', 'mailto:', 'app:', 'plugin:')) or not text:
                continue
            text = text[1:text.index('>')] if text.startswith('<') and '>' in text else re.split(r'\s+["\']', text, maxsplit=1)[0]
            text = unquote(text.split('#')[0])
            target = Path(os.path.abspath(path.parent / text))
            item = {'document': path.relative_to(ROOT).as_posix(), 'target': text}
            (checked if target.exists() else missing).append(item)
    write(output, {'checked_local_links': len(checked) + len(missing), 'accessible': len(checked),
                   'missing': missing, 'status': 'passed' if not missing else 'failed'})
    print(f'Local links: {len(checked)} accessible, {len(missing)} missing.')
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('refresh', 'check'))
    parser.add_argument('--output', type=Path, default=MIGRATION / 'links.json')
    args = parser.parse_args()
    if args.phase == 'refresh':
        refresh()
    else:
        if check_links(args.output):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
