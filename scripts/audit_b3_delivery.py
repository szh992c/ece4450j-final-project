"""Audit current B3 PDF/PPTX content, provenance, EDA and selected source images."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image
from scipy.stats import rankdata
from torchvision.datasets import CIFAR10

from scripts.report_b3_ensemble import verify_audited_run
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import verify_run
from src.final_data import condition_dataset, verify_corruption_files
from src.final_protocol import load_protocol, verify_assets
from src.reliability_features import load_reliability_cache

ROOT = Path(__file__).resolve().parent.parent
DELIVERY = ROOT/'outputs/course-delivery-20261117'
NS = {'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
      'c': 'http://schemas.openxmlformats.org/drawingml/2006/chart'}


def verify_evidence_sources(evidence_path):
    report = json.loads(evidence_path.read_text(encoding='utf-8'), object_pairs_hook=unique_keys)
    sources = report.get('source_sha256', {})
    if not sources:
        raise ValueError('Verification evidence must bind its source files.')
    for name, expected in sources.items():
        if file_sha256(ROOT/name) != expected:
            raise ValueError(f'Verification evidence is stale: {name}')
    return report


def verify_command_evidence(evidence_path):
    report = verify_evidence_sources(evidence_path)
    expected_sources = {p.relative_to(ROOT).as_posix()
                        for directory in ('src', 'scripts', 'tests')
                        for p in (ROOT/directory).rglob('*.py') if '__pycache__' not in p.parts}
    if not expected_sources.issubset(report['source_sha256']):
        raise ValueError('Unit-test evidence does not cover the current Python sources.')
    commands = report['commands']
    unit_argv, pip_argv = commands['unittest'].get('argv', []), commands['pip-check'].get('argv', [])
    if (len(unit_argv) < 6 or unit_argv[1:6] != ['-m', 'unittest', 'discover', '-s', 'tests']
            or unit_argv[6:] not in ([], ['-v'], ['-q'])
            or pip_argv[1:] != ['-m', 'pip', 'check']
            or Path(unit_argv[0]).resolve() != Path(pip_argv[0]).resolve()):
        raise ValueError('Evidence must run full unittest discovery and pip check with the same interpreter.')
    for name in ('unittest', 'pip-check'):
        command = commands[name]
        if Path(command.get('cwd', '')).resolve() != ROOT:
            raise ValueError('Verification command ran outside the current project root.')
        log = ROOT/command['log']
        if command['exit_code'] != 0 or file_sha256(log) != command['log_sha256']:
            raise ValueError(f'Invalid command verification evidence: {name}')
    unit_log = (ROOT/commands['unittest']['log']).read_text(encoding='utf-8')
    match = re.search(r'^Ran (\d+) tests in ', unit_log, re.MULTILINE)
    if (not match or int(match.group(1)) < 1
            or int(match.group(1)) != commands['unittest']['tests_run']
            or not re.search(r'^OK\s*$', unit_log, re.MULTILINE)):
        raise ValueError('Unit-test log does not confirm the recorded successful test count.')
    pip_log = (ROOT/commands['pip-check']['log']).read_text(encoding='utf-8')
    if 'No broken requirements found.' not in pip_log:
        raise ValueError('Dependency-check log does not confirm success.')
    return commands['unittest']['tests_run']


def verify_visual_evidence(evidence_path, pdfs, presentation):
    report = verify_evidence_sources(evidence_path)
    expected = {(DELIVERY/'deliverables'/f'{name}.pdf').relative_to(ROOT).as_posix(): item['sha256']
                for name, item in pdfs.items()}
    expected[presentation.relative_to(ROOT).as_posix()] = file_sha256(presentation)
    for name, digest in expected.items():
        if report['source_sha256'].get(name) != digest:
            raise ValueError(f'Visual review does not cover the final artifact: {name}')
    expected_pages = {(DELIVERY/'deliverables'/f'{name}.pdf').relative_to(ROOT).as_posix(): item['pages']
                      for name, item in pdfs.items()}
    expected_pages[presentation.relative_to(ROOT).as_posix()] = 10
    expected_slots = {(name, page) for name, count in expected_pages.items() for page in range(1, count+1)}
    renders = report.get('renders', [])
    slots = [(item['artifact'], item['page_number']) for item in renders]
    images = [item['image'] for item in renders]
    if (report.get('visually_reviewed') is not True
            or len(slots) != len(expected_slots) or set(slots) != expected_slots
            or len(set(images)) != len(images)
            or set(report.get('reviewed_images', [])) != set(images)):
        raise ValueError('Visual review must record every final PDF page and slide rendering.')
    receipts = {}
    for item in renders:
        artifact, image, receipt_name = item['artifact'], item['image'], item['render_receipt']
        if (item['artifact_sha256'] != expected[artifact]
                or report['source_sha256'].get(image) != item['image_sha256']
                or receipt_name not in report['source_sha256']):
            raise ValueError('Visual review is missing a bound rendering source or image.')
        if receipt_name not in receipts:
            receipts[receipt_name] = json.loads((ROOT/receipt_name).read_text(encoding='utf-8'))
        receipt = receipts[receipt_name]
        source = (ROOT/receipt['source']).resolve()
        if source != (ROOT/artifact).resolve() or receipt['source_sha256'] != expected[artifact]:
            raise ValueError('Rendering receipt does not match the final artifact version.')
        matching = [record for record in receipt['renders'] if record['page_number'] == item['page_number']]
        if (len(matching) != 1 or (ROOT/matching[0]['image']).resolve() != (ROOT/image).resolve()
                or matching[0]['image_sha256'] != item['image_sha256']):
            raise ValueError('Rendering receipt does not match the reviewed page image.')
    return report


def verify_team_metadata(metadata):
    members = metadata.get('members')
    if not isinstance(members, list) or (members and not metadata['team_size_min'] <= len(members) <= metadata['team_size_max']):
        raise ValueError('Team members must be empty while pending, or contain the permitted team size.')
    identities = []
    for member in members:
        if not isinstance(member, dict) or any(not isinstance(member.get(key), str) or not member[key].strip()
                                               for key in ('name', 'student_id')):
            raise ValueError('Each supplied team member needs a name and student_id.')
        identities.append(member['student_id'].strip())
    if len(set(identities)) != len(identities):
        raise ValueError('Supplied student IDs must be unique.')
    return len(members)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate metadata key: {key}')
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf-python', required=True)
    parser.add_argument('--slide-build', type=Path, required=True)
    parser.add_argument('--verification-evidence', type=Path, required=True)
    parser.add_argument('--visual-review-evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=DELIVERY/'review/delivery-audit.json')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    test_count = verify_command_evidence(args.verification_evidence)
    metadata = json.loads((ROOT/'docs/course/course-metadata.json').read_text(encoding='utf-8'), object_pairs_hook=unique_keys)
    assert metadata['presentation_minutes'] == 7 and metadata['presentation_qa_minutes'] == 3
    team_size = verify_team_metadata(metadata)
    assert file_sha256(ROOT/'IntroML-FinalProject.pdf') == metadata['requirements_sha256']
    run = ROOT/'outputs/b3-ensemble-20261117-161741/evaluation-v3'
    summary, audit = verify_audited_run(run, run.parent/'audit-verified-v2')
    content = json.loads((args.slide_build/'content.json').read_text(encoding='utf-8'))
    for name, digest in content['sourceSha256'].items():
        assert file_sha256(Path(name)) == digest
    assert len(content['slides']) == 10
    assert sum(s['seconds'] for s in content['slides'] if not s['appendix']) == 420
    expected_pages = {'proposal': 1, 'baseline-checkpoint': 2, 'final-report': 13, 'ai-use-statement': 1,
                      'individual-contributions': 1, 'eda-and-corruption-cases': 4, 'presentation': 3}
    extract = "from pypdf import PdfReader; import json,sys; r=PdfReader(sys.argv[1]); print(json.dumps({'pages':len(r.pages),'text':'\\n'.join(p.extract_text() for p in r.pages)},ensure_ascii=True))"
    pdfs = {}
    for name, count in expected_pages.items():
        p = DELIVERY/'deliverables'/f'{name}.pdf'
        result = subprocess.run([args.pdf_python, '-c', extract, str(p)], check=True, capture_output=True, text=True, encoding='utf-8')
        item = json.loads(result.stdout)
        assert item['pages'] == count and '\ufffd' not in item['text']
        assert len(item['text']) > 400
        if name == 'final-report':
            for method in ('MSP', 'RM-Clean', 'RM-Augmented', 'Ensemble-MSP'):
                for domain in ('clean', 'corruption_macro'):
                    assert f"{summary[domain][method]['error_auroc']:.6f}" in item['text']
            for number in ('95.67', '0.941884', '0.833283', '1.1889', '22.8222', '0.142949', '1.055714', '-0.000361'):
                assert number in item['text']
            assert 'B3_ENSEMBLE_RESULTS' not in item['text']
        pdfs[name] = {'pages': item['pages'], 'sha256': file_sha256(p)}
    with zipfile.ZipFile(DELIVERY/'deliverables/presentation-final.pptx') as package:
        assert package.testzip() is None
        slides = sorted([n for n in package.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml', n)],
                        key=lambda n: int(re.search(r'(\d+)\.xml', n).group(1)))
        assert len(slides) == 10
        table_count, hidden, checked_cells = 0, [], 0
        for number, filename in enumerate(slides, 1):
            node = ET.fromstring(package.read(filename))
            if node.get('show') == '0':
                hidden.append(number)
            tables = node.findall('.//a:tbl', NS)
            table_count += len(tables)
            expected = content['slides'][number-1]
            if 'table' in expected:
                # Text-only traversal avoids unrelated XML metadata from cells.
                actual = [[''.join(t.text or '' for t in cell.findall('.//a:t', NS))
                           for cell in row.findall('a:tc', NS)] for row in tables[0].findall('a:tr', NS)]
                assert actual == expected['table'], (number, actual)
                checked_cells += sum(len(row) for row in actual)
        assert table_count == 5 and hidden == [9, 10]
        charts = [n for n in package.namelist() if re.fullmatch(r'chart\d+\.xml', Path(n).name)]
        assert len(charts) == 1
        node = ET.fromstring(package.read(charts[0]))
        values = [float(v.text) for v in node.findall('.//c:ser/c:val/c:numRef/c:numCache/c:pt/c:v', NS)]
        expected = [summary['clean'][m]['error_auroc'] for m in ('MSP', 'Margin', 'RM-Clean', 'Ensemble-MSP')]
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-14)
        assert len([n for n in package.namelist() if n.startswith('ppt/embeddings/') and n.endswith('.xlsx')]) == 1
        assert len([n for n in package.namelist() if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml', n)]) == 10
    receipt = json.loads((args.slide_build/'presentation.validation.json').read_text(encoding='utf-8'))
    assert receipt['finalSha256'] == file_sha256(DELIVERY/'deliverables/presentation-final.pptx')
    visual_review = verify_visual_evidence(args.visual_review_evidence, pdfs,
                                         DELIVERY/'deliverables/presentation-final.pptx')
    analysis_path = ROOT/'outputs/b3-analysis-20261117-v3'
    analysis = verify_run(analysis_path)
    protocol = load_protocol(ROOT/'outputs/final-protocol-v1.json')
    verify_assets(protocol)
    records, _ = load_reliability_cache(Path(protocol['train_cache']))
    ranks = np.column_stack([rankdata(records['features'][:, i]) for i in range(4)])
    np.testing.assert_allclose(np.corrcoef(ranks.T), analysis['training_spearman'], rtol=0, atol=2e-15)
    cases = json.loads((analysis_path/'cases.json').read_text(encoding='utf-8'))['cases']
    data = CIFAR10(ROOT/'data', train=False, download=False)
    pre_sliced, _, _ = verify_corruption_files(ROOT/'data/cifar10-c')
    views = 0
    for case in cases:
        identity = case['original_image_id']
        assert case['true_label'] == data.targets[identity]
        for view in case['views']:
            name = view['condition']
            pixels = data.data[identity] if name == 'clean' else condition_dataset(ROOT/'data/cifar10-c',
                name.rsplit('-', 1)[0], int(name.rsplit('-', 1)[1]), np.asarray(data.targets), pre_sliced).pixels[identity]
            np.testing.assert_array_equal(np.asarray(Image.open(view['image'])), pixels)
            with np.load(ROOT/'outputs/final-experiments-20261114-235920-226123'/name/'records.npz', allow_pickle=False) as original:
                names = list(original['score_names'])
                assert int(original['predicted_labels'][identity]) == view['predicted_label']
                assert bool(original['correct'][identity]) == view['correct']
                assert 1-original['error_scores'][identity, names.index('MSP')] == view['msp']
                score = original['error_scores'][identity, names.index('RM-Clean')]
                assert 1-score == view['rm_clean']
                assert bool(score <= protocol['thresholds']['RM-Clean']['error_score_max']) == view['rm_accept']
            views += 1
    sources = [p for p in (ROOT/'docs/course').glob('*') if p.is_file()]
    sources += [Path(__file__), ROOT/'scripts/build_course_pdfs.py', ROOT/'scripts/build_b3_presentation.mjs',
                ROOT/'scripts/build_b3_submission.py', ROOT/'scripts/replay_b3_ensemble.py',
                ROOT/'scripts/replay_submission.py', ROOT/'scripts/render_course_presentation.mjs',
                ROOT/'docs/experiments/cleanup-20261117.md',
                args.verification_evidence.resolve(), args.visual_review_evidence.resolve(),
                ROOT/'docs/experiments/b3-ensemble-results.md', *list((DELIVERY/'deliverables').glob('*.pdf')),
                DELIVERY/'deliverables/presentation-final.pptx']
    command_report = verify_evidence_sources(args.verification_evidence)
    sources += [ROOT/item['log'] for item in command_report['commands'].values()]
    report = {'status': 'passed', 'pdfs': pdfs, 'slides': 10, 'main_slides': 8, 'hidden_slides': hidden, 'planned_seconds': 420,
              'native_tables': table_count, 'native_table_cells_verified': checked_cells, 'native_charts': 1,
              'native_chart_numbers_verified': 4, 'embedded_workbooks': 1,
              'training_spearman_independently_recomputed': True, 'case_source_pixels_labels_scores_verified': views,
              'independent_ensemble_audit': audit['audited_run'], 'full_unit_tests_passed': test_count,
              'pip_check_passed': True, 'pdf_and_slide_renderings_visually_reviewed': True,
              'verification_evidence': args.verification_evidence.resolve().relative_to(ROOT).as_posix(),
              'visual_review_evidence': args.visual_review_evidence.resolve().relative_to(ROOT).as_posix(),
              'native_powerpoint_checked': visual_review.get('native_powerpoint_checked', False),
              'team_members_supplied': team_size, 'team_identity_verified': False,
              'platform_submission_verified': False,
              'rendering_warnings': visual_review.get('rendering_warnings', []),
              'source_sha256': {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sources}}
    write_json(args.output, report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('pdfs','source_sha256')}, indent=2))


if __name__ == '__main__':
    main()
