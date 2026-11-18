"""Create fresh B3 material and reproduction ZIPs and verify every archived file."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from scripts.audit_b3_delivery import verify_command_evidence, verify_visual_evidence
from scripts.report_b3_ensemble import verify_audited_run
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import verify_run

ROOT = Path(__file__).resolve().parent.parent
DELIVERY = ROOT/'outputs/course-delivery-20261117'
ENSEMBLE = ROOT/'outputs/b3-ensemble-20261117-161741'


def tree(directory):
    return [p for p in directory.rglob('*') if p.is_file()
            and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.pyo')]


def archive(target, paths, note):
    files = {p.relative_to(ROOT).as_posix(): p for p in sorted(set(paths))}
    manifest = {name: {'bytes': p.stat().st_size, 'sha256': file_sha256(p)} for name, p in files.items()}
    note_bytes = note.encode('utf-8')
    manifest['PACKAGE-README.md'] = {'bytes': len(note_bytes), 'sha256': hashlib.sha256(note_bytes).hexdigest()}
    manifest_bytes = (json.dumps({'files': manifest, 'raw_datasets_included': False,
                                 'sample_case_images_included': True}, ensure_ascii=False, indent=2)+'\n').encode('utf-8')
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as package:
        for name, p in files.items():
            package.write(p, name)
        package.writestr('package-manifest.json', manifest_bytes)
        package.writestr('PACKAGE-README.md', note_bytes)
    with zipfile.ZipFile(target) as package:
        if package.testzip() is not None:
            raise ValueError('ZIP CRC validation failed.')
        if package.read('package-manifest.json') != manifest_bytes:
            raise ValueError('ZIP manifest differs from the generated manifest.')
        for name, info in manifest.items():
            with package.open(name) as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != info['sha256']:
                    raise ValueError(f'ZIP content differs: {name}')
    return {'file': target.name, 'bytes': target.stat().st_size, 'sha256': file_sha256(target),
            'files_verified': len(manifest), 'all_zip_file_sha256_verified': True,
            'package_manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DELIVERY/'packages')
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('Package outputs must stay in the project workspace.')
    summary, _ = verify_audited_run(ENSEMBLE/'evaluation-v3', ENSEMBLE/'audit-verified-v2')
    for run in (ENSEMBLE/'member-43', ENSEMBLE/'member-44', ROOT/'outputs/b3-analysis-20261117-v3',
                ROOT/'outputs/final-experiments-20261114-235920-226123'):
        verify_run(run)
    audit_path = DELIVERY/'review/delivery-audit.json'
    delivery_audit = json.loads(audit_path.read_text(encoding='utf-8'))
    if delivery_audit.get('status') != 'passed':
        raise ValueError('A completed current delivery audit is required before packaging.')
    for name, expected in delivery_audit['source_sha256'].items():
        if file_sha256(ROOT/name) != expected:
            raise ValueError(f'Course sources changed after audit: {name}')
    verification_path = ROOT/delivery_audit['verification_evidence']
    visual_review_path = ROOT/delivery_audit['visual_review_evidence']
    test_count = verify_command_evidence(verification_path)
    if test_count != delivery_audit['full_unit_tests_passed']:
        raise ValueError('Delivery audit and verified unit-test count differ.')
    visual_review = verify_visual_evidence(visual_review_path, delivery_audit['pdfs'],
                                          DELIVERY/'deliverables/presentation-final.pptx')
    course = [p for p in tree(ROOT/'docs/course') if '_archive' not in p.parts]
    artifacts = list((DELIVERY/'deliverables').glob('*.pdf')) + [DELIVERY/'deliverables/presentation-final.pptx']
    assets = (tree(ROOT/'outputs/b3-analysis-20261117-v3')
              + tree(DELIVERY/'ensemble-figures-v2')
              + tree(ROOT/'outputs/course-materials/paper-assets')
              + list((ROOT/'outputs/final-analysis-20261115-002450-037160').glob('case-*.png')))
    materials = [*course, *artifacts, *assets, ROOT/'IntroML-FinalProject.pdf', audit_path, visual_review_path,
                 ROOT/'docs/experiments/b3-ensemble-results.md', ROOT/'docs/experiments/b3-ensemble-plan.md',
                 ROOT/'docs/experiments/cleanup-20261117.md']
    materials += [ROOT/item['image'] for item in visual_review['renders']]
    materials += [ROOT/item['render_receipt'] for item in visual_review['renders']]
    note = '''# B3 课程交付包（2026-11-18）

从 docs/course/README.md 进入当前材料。docs/course/deliverables 中使用一页英文proposal.pdf和presentation-final.pptx。团队为Duo Lin（524370910195）、Ziheng Shao（524370910255）；实质贡献、人工核验、排练及平台提交状态仍待补。课程来源PDF随包保存，仅供本项目要求核对。

Ensemble是固定历史测试扩展，不构成新的独立确认。原始CIFAR数据未打包，少量案例图属于解释证据。材料包只含课程来源与展示资产，不支持训练；复现包另含代码、权重和完整预测。完整项目导航还包含未随包保存的历史探索路径。

复现包解压后，安装根目录requirements.txt（实验Python3.11），在解压根目录运行：

```powershell
python -m scripts.replay_submission --output-dir outputs/original-cache-replay
python -m scripts.replay_b3_ensemble --output outputs/ensemble-cache-replay
```

两种回放均无需原始数据或GPU，不训练、不重选阈值，比较重算CSV与保存结果逐字节一致。B3回放保留各方法自己的类别与错误标签。完整bootstrap已保存，回放不重抽样。summary/protocol的原机路径按原字节保留；B3缓存回放通过摘要识别来源，不依赖原机路径。

报告中的完整B3图片评估与重推审计命令限定为原工作区使用，保存协议中的checkpoint路径尚未提供B3迁移入口。解压到新目录后，两项缓存回放可直接使用；新成员训练可在安装依赖及下载数据后独立执行，但完整B3图片评估／审计不能按原命令直接迁移。原RM Demo可使用原协议迁移入口。审计抽样重推需要CUDA，CPU Demo概率差异已披露。训练恢复状态保留，未进行断电恢复演练。
'''
    protocol = json.loads((ROOT/'outputs/final-protocol-v1.json').read_text(encoding='utf-8'))
    code = [ROOT/n for n in ('README.md', 'CHANGELOG.md', 'requirements.txt', '.gitignore', '.gitattributes')]
    code += [p for directory in ('src', 'scripts', 'tests', 'docs', 'third_party')
             for p in tree(ROOT/directory) if '_archive' not in p.parts and p.suffix not in ('.pt', '.pth')]
    evidence = [ROOT/'outputs/final-protocol-v1.json', *map(Path, protocol['input_sha256'])]
    for run in ('outputs/final-experiments-20261114-235920-226123',
                'outputs/rm-clean-mvp-20261114-212830-479925', protocol['model_run'],
                'outputs/final-analysis-20261115-002450-037160'):
        evidence += tree(ROOT/run)
    evidence += [p for directory in ('member-43', 'member-44', 'evaluation-v3', 'audit-verified-v2')
                 for p in tree(ENSEMBLE/directory)]
    evidence += list(ENSEMBLE.glob('*.log')) + list(ENSEMBLE.glob('*.process.json'))
    evidence += [ROOT/'outputs/course-materials/review/submission-replay-audit.json',
                 DELIVERY/'review/analysis-audit.json', ROOT/'data/splits/cifar10-seed42.json']
    evidence += [verification_path, *[ROOT/item['log'] for item in
                  json.loads(verification_path.read_text(encoding='utf-8'))['commands'].values()]]
    evidence += [ROOT/'outputs/train-20261114-154340-749171'/n for n in
                 ('config.json', 'summary.json', 'history.json', 'requirements-lock.txt',
                  'startup-check.json', 'source-hashes.json')]
    missing = [str(p) for p in set([*materials, *code, *evidence]) if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing package sources: '+', '.join(sorted(missing)))
    output.mkdir(parents=True, exist_ok=False)
    compact = archive(output/'course-materials.zip', materials, note)
    full = archive(output/'reproduction-package.zip', [*materials, *code, *evidence], note)
    write_json(output/'package-summary.json', {'packages': [compact, full], 'members': summary['members'],
                'original_image_count': 10000, 'conditions': 13, 'platform_submission_verified': False})
    print(json.dumps({'packages': [compact, full]}, indent=2))


if __name__ == '__main__':
    main()
