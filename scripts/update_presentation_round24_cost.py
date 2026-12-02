"""Sync the current Chinese course deck with the Round 24 GPU cost run."""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / 'docs/presentations/current-method-20261120/deliverables/current-method-zh-20261202.pptx'
BACKUP = ROOT / 'outputs/presentations/round24-cost/current-method-zh-20261202-before-cost.pptx'

REPLACEMENTS = {
    'ppt/slides/slide1.xml': (
        '<a:t>第十四轮 · 五组完整训练与外部确认 · 2026-11-23</a:t>',
        '<a:t>课程实验更新 · B3 与 SURE 诊断 · 2026-12-02</a:t>',
    ),
    'ppt/slides/slide9.xml': (
        '<a:t>分类答案不变，但每张图需要第二次主干前向。</a:t>',
        '<a:t>分类答案不变；GPU 实测双模型 batch 1 平均 1.84×，CE 增加 2.664 ms。</a:t>',
    ),
    'ppt/slides/slide16.xml': (
        '<a:t>个。</a:t></a:r></a:p>',
        '<a:t>个。</a:t></a:r></a:p>'
        '<a:p><a:r><a:rPr lang="zh-CN" altLang="en-US" sz="2400">'
        '<a:solidFill><a:srgbClr val="526579"/></a:solidFill>'
        '<a:latin typeface="Microsoft YaHei" panose="020B0503020204020204" pitchFamily="34" charset="-122"/>'
        '</a:rPr><a:t>GPU 计时 5 轮：CE +2.664 ms [2.610, 2.716]，pair +2.492 ms [2.443, 2.543]。</a:t></a:r></a:p>',
    ),
}


def update_deck(source: Path, destination: Path) -> dict[str, int]:
    replacements_seen = {name: 0 for name in REPLACEMENTS}
    with zipfile.ZipFile(source, 'r') as incoming, \
            zipfile.ZipFile(destination, 'w') as outgoing:
        for info in incoming.infolist():
            payload = incoming.read(info.filename)
            if info.filename in REPLACEMENTS:
                old, new = REPLACEMENTS[info.filename]
                text = payload.decode('utf-8')
                if text.count(old) != 1:
                    raise ValueError(f'Expected one editable target in {info.filename}: {text.count(old)}')
                payload = text.replace(old, new).encode('utf-8')
                replacements_seen[info.filename] += 1
            copied = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            copied.compress_type = info.compress_type
            copied.external_attr = info.external_attr
            copied.internal_attr = info.internal_attr
            copied.create_system = info.create_system
            outgoing.writestr(copied, payload)
    if any(value != 1 for value in replacements_seen.values()):
        raise ValueError(f'Incomplete deck update: {replacements_seen}')
    return replacements_seen


def make_visible_copy(source: Path, destination: Path) -> None:
    """Create a temporary all-slides-visible PPTX for a complete PDF export."""
    with zipfile.ZipFile(source, 'r') as incoming, \
            zipfile.ZipFile(destination, 'w') as outgoing:
        for info in incoming.infolist():
            payload = incoming.read(info.filename)
            if info.filename.startswith('ppt/slides/slide') and info.filename.endswith('.xml'):
                payload = payload.replace(b' show="0">', b'>')
            copied = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            copied.compress_type = info.compress_type
            copied.external_attr = info.external_attr
            copied.internal_attr = info.internal_attr
            copied.create_system = info.create_system
            outgoing.writestr(copied, payload)


def apply_cost_layout_fix(source: Path, destination: Path) -> None:
    old_y, new_y = (b'<a:off x="584200" y="4686300"/>',
                    b'<a:off x="584200" y="5280000"/>')
    with zipfile.ZipFile(source, 'r') as incoming, \
            zipfile.ZipFile(destination, 'w') as outgoing:
        replaced = 0
        for info in incoming.infolist():
            payload = incoming.read(info.filename)
            if info.filename == 'ppt/slides/slide16.xml':
                if payload.count(old_y) != 1:
                    raise ValueError(f'Unexpected slide-16 layout targets: {payload.count(old_y)}')
                payload = payload.replace(old_y, new_y)
                payload = payload.replace(b'round24/results.md', b'round24/cost-results.md')
                replaced += 1
            copied = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            copied.compress_type = info.compress_type
            copied.external_attr = info.external_attr
            copied.internal_attr = info.internal_attr
            copied.create_system = info.create_system
            outgoing.writestr(copied, payload)
    if replaced != 1:
        raise ValueError('Cost layout fix did not update slide 16')


def update_slide9_source(source: Path, destination: Path) -> None:
    with zipfile.ZipFile(source, 'r') as incoming, \
            zipfile.ZipFile(destination, 'w') as outgoing:
        for info in incoming.infolist():
            payload = incoming.read(info.filename)
            if info.filename == 'ppt/slides/slide9.xml':
                payload = payload.replace(b'round24/results.md', b'round24/cost-results.md')
            copied = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            copied.compress_type = info.compress_type
            copied.external_attr = info.external_attr
            copied.internal_attr = info.internal_attr
            copied.create_system = info.create_system
            outgoing.writestr(copied, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deck', type=Path, default=DECK)
    parser.add_argument('--backup', type=Path, default=BACKUP)
    args = parser.parse_args()
    source = args.deck.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    args.backup.parent.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source, args.backup)
    temporary = source.with_name(source.name + '.updating')
    counts = update_deck(source, temporary)
    os.replace(temporary, source)
    print({'updated_slides': sorted(name.rsplit('/', 1)[-1] for name in counts), 'backup': str(args.backup)})


if __name__ == '__main__':
    main()
