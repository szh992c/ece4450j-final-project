"""Extract official CIFAR-10-C views and edit the native course presentation."""

import argparse
import hashlib
import json
import pickle
import re
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)
HISTORICAL = ('gaussian_noise', 'motion_blur', 'fog', 'jpeg_compression')
CONFIRMATORY = ('shot_noise', 'defocus_blur', 'frost', 'elastic_transform')
LABELS = {'gaussian_noise': 'Gaussian noise', 'motion_blur': 'Motion blur', 'fog': 'Fog',
          'jpeg_compression': 'JPEG compression', 'shot_noise': 'Shot noise',
          'defocus_blur': 'Defocus blur', 'frost': 'Frost', 'elastic_transform': 'Elastic transform'}
ASSETS = ROOT / 'docs/course/assets'
EVIDENCE = ROOT / 'docs/course/data/cifar10c-overview-evidence.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def extract_images():
    with (ROOT / 'data/cifar-10-batches-py/test_batch').open('rb') as handle:
        test = pickle.load(handle, encoding='bytes')
    pixels = test[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    assert pixels.shape == (10000, 32, 32, 3)
    labels = np.asarray(test[b'labels'])
    assert labels[89] == labels[28] == 9
    historical = read(ROOT / 'docs/experiments/round27/evidence/phase2-summary.json')
    confirmatory = read(ROOT / 'docs/experiments/round27/evidence/phase2-blind-summary.json')
    assert set(historical['per_corruption']) == {f'{c}-{s}' for c in HISTORICAL for s in (1, 3, 5)}
    assert set(confirmatory['domains']) == {f'{c}-{s}' for c in CONFIRMATORY for s in (1, 3, 5)}
    records = []

    def save(pixels, index, condition, source, source_sha):
        path = ASSETS / f'cifar10c-overview-{condition}-id{50000+index}.png'
        Image.fromarray(pixels).save(path)
        with Image.open(path) as saved:
            np.testing.assert_array_equal(np.asarray(saved), pixels)
        records.append({'file': path.relative_to(ROOT).as_posix(), 'sha256': digest(path),
                        'source': source.relative_to(ROOT).as_posix(), 'source_sha256': source_sha,
                        'sample_index': index, 'image_id': 50000+index, 'label': 9,
                        'condition': condition, 'size': [32, 32], 'pixels_exact': True})

    source = ROOT / 'data/cifar-10-batches-py/test_batch'
    for index in (89, 28):
        save(pixels[index], index, 'clean', source, digest(source))
    for directory, corruptions in (('cifar10-c', HISTORICAL), ('cifar10-c-blind', CONFIRMATORY)):
        data = ROOT / 'data' / directory
        np.testing.assert_array_equal(np.load(data/'labels.npy', allow_pickle=False)[:10000], labels)
        provenance = read(data/'source.json')
        for corruption in corruptions:
            for severity in (1, 3, 5):
                if severity != 3 and corruption != 'gaussian_noise':
                    continue
                filename = f'{corruption}-{severity}.npy'
                source = data / filename
                sha = digest(source)
                assert sha == provenance['extracted'][filename]['sha256']
                views = np.load(source, allow_pickle=False, mmap_mode='r')
                assert views.shape == (10000, 32, 32, 3) and views.dtype == np.uint8
                save(views[89], 89, f'{corruption}-{severity}', source, sha)
                if corruption == 'gaussian_noise' and severity == 3:
                    save(views[28], 28, f'{corruption}-{severity}', source, sha)
                views._mmap.close()

    case_path = ROOT / 'outputs/course-materials/case-study-20261206.json'
    cases = read(case_path)
    selected = [row for row in cases['cases'] if row['sample_index'] in (89, 28)]
    decisions = ROOT / 'outputs/experiments/round16/runs/comparison-20261126/evaluation/gaussian_noise-3/group-1'
    probability_rechecks = []
    for filename, key in (('MSP-decisions.npz', 'msp_1x'), ('SURE-decisions.npz', 'orig_sure_1x')):
        with np.load(decisions/filename, allow_pickle=False) as saved:
            for case in selected:
                index = case['sample_index']
                assert int(saved['ids'][index]) == case['image_id']
                probs = saved['class_probabilities'][0, index]
                assert int(probs.argmax()) == 6  # Both baseline models predict frog.
                # Separate historical forward paths differ slightly; verify the displayed precision.
                assert f'{100*float(probs.max()):.1f}' == f"{100*case[key]['msp']:.1f}"
                probability_rechecks.append({'method': key, 'image_id': case['image_id'],
                    'saved_probability': float(probs.max()), 'case_probability': case[key]['msp'],
                    'difference_probability': float(probs.max())-case[key]['msp'],
                    'displayed_one_decimal_percent_matches': True, 'exact_probability_matches': False})
    evidence = {'schema': 'course-cifar10c-overview-v1', 'historical': list(HISTORICAL),
                'confirmatory': list(CONFIRMATORY), 'severities': [1, 3, 5],
                'conditions_per_group': 12, 'samples_per_condition': 10000,
                'unique_test_originals': 10000, 'labels_unchanged': True,
                'assets': records, 'case_source': case_path.relative_to(ROOT).as_posix(),
                'case_source_sha256': digest(case_path), 'seed': 142, 'cases': selected,
                'baseline_predictions_rechecked_from_saved_probabilities': True,
                'probability_rechecks': probability_rechecks,
                'apr_predictions_source': 'Previously verified course case artifact; no new model inference.',
                'dataset_reference': 'https://github.com/hendrycks/robustness',
                'dataset_download': 'https://zenodo.org/records/2535967',
                'model_evaluation_rerun': False, 'training_rerun': False}
    EVIDENCE.write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf-8', newline='\n')
    return evidence


def update_script():
    path = ROOT / 'docs/course/presentation.md'
    text = path.read_text(encoding='utf-8')
    body = ('Our question is whether one model can identify unreliable predictions under corruption as well as a three-member ensemble, using one forward pass. '
            'We train on clean CIFAR-10 and use clean CIFAR-10 validation to select checkpoints and calibrate scoring. '
            'CIFAR-10-C is used only for testing: it corrupts the same ten thousand test images while keeping labels unchanged. '
            'We evaluate four historical and four later confirmatory corruption types at severities one, three and five. '
            'We measure classification accuracy, errors among the accepted ninety percent, error ranking and calibration.')
    text = re.sub(r'(### Slide 2 \|[^\n]+\n\n提示：)[^\n]+',
                  r'\1先完整读出 RQ：单模型能否在一次前向内，像三模型集成一样识别受扰图片的不可靠预测；再明确 CIFAR-10 用于训练、干净 CIFAR-10 Val 用于选模和标定，CIFAR-10-C 仅用于 TEST。指同一卡车的同标签受扰视图引出数据；两组各 12 条件，详细图示见 A9。', text)
    text = re.sub(r'(### Slide 2 \|.*?\n\n> )[^\n]+', lambda m: m[1]+body, text, flags=re.S)
    text = text.replace('11 main slides + 8 hidden Q&A slides', '11 main slides + 9 hidden Q&A slides')
    text = text.replace('第 12–19 页在正常放映时隐藏，PDF 保留全部 19 页；A8 为 Round 29 标签噪声扩展。',
                        '第 12–20 页在正常放映时隐藏，PDF 保留全部 20 页；A8 为 Round 29 标签噪声扩展，A9 为 CIFAR-10-C 数据、条件和错误说明。')
    text = text.replace('提示：只指两张 Gaussian Noise 图片；组合方法的拒答不能单独归因为 M2。',
                        '提示：先指两张卡车的干净／Gaussian Noise 3 对照，再读真实类别 truck 与错误预测 frog／bird；区分被改正的分类与仍错误但被拒答的分类。图为描述性案例，不能代表全部图片；组合拒答不能单独归因为 M2。')
    question = ('| CIFAR-10-C 与选用集合是什么？Slide 2 / A9 | CIFAR-10-C applies image corruptions to the same 10,000 test originals and keeps class labels unchanged. '
                'We use four historical development types and four later confirmatory types, each at severities 1, 3 and 5. '
                'Each group has 12 conditions, with repeated originals, not 120,000 independent images. '
                'A classification error means the predicted class differs from the original label; corruption is not a label error. CIFAR-10N instead changes training labels. |\n')
    if '| CIFAR-10-C 与选用集合是什么？' not in text:
        text = text.replace('| SURE 的 loss 怎么设计？', question+'| SURE 的 loss 怎么设计？')
    paragraphs = re.findall(r'^> (.+)$', text.split('## Final spoken script')[1].split('## Q&A preparation')[0], re.M)
    counts = [len(p.split()) for p in paragraphs]
    total = sum(counts)
    text = re.sub(r'正文按空白分词为 \d+ 词（Part I \d+，Part II \d+）',
                  f'正文按空白分词为 {total} 词（Part I {sum(counts[:5])}，Part II {sum(counts[5:])}）', text)
    seconds = round(total / 130 * 60)
    text = re.sub(r'纯口播约 \d+ 分 \d+ 秒', f'纯口播约 {seconds//60} 分 {seconds%60} 秒', text, count=1)
    if '\n- CIFAR-10-C 数据说明：' not in text:
        text += ('\n- CIFAR-10-C 数据说明：第 2 页为主讲概览，第 8 页为两组真实标签／预测案例，A9 为全部 8 类及强度对照。'
                 '图片从官方落盘数组按原索引提取，未重新生成扰动；[像素与案例证据](data/cifar10c-overview-evidence.json)记录来源哈希。'
                 '使用 [原生编辑构建器](../../scripts/add_cifar10c_presentation_overview.py) 复现，未训练或新增模型评测。\n')
    ending = '\r\n' if b'\r\n' in path.read_bytes() else '\n'
    path.write_text(text, encoding='utf-8', newline=ending)
    return paragraphs, total


class Page:
    def __init__(self, source, keep_chrome=False):
        self.tree = ET.parse(source)
        self.root = self.tree.getroot()
        for child in list(self.root):
            background = (child.tag == f'{{{SVG}}}rect' and child.get('x') == '0'
                          and child.get('y') == '0' and child.get('width') == '1280'
                          and child.get('height') == '720')
            if keep_chrome and (background or child.get('id') in ('shape-22', 'shape-2', 'shape-3', 'shape-4', 'shape-5')):
                continue
            self.root.remove(child)

    def text(self, value, x, y, size=21, color='#0F2537', bold=False, width=None):
        group = ET.SubElement(self.root, f'{{{SVG}}}g', id=f'overview-text-{len(self.root)}', **{
            'data-pptx-bounds': f'{x} {y-size} {width or 1232-x} {size*1.5}'})
        node = ET.SubElement(group, f'{{{SVG}}}text', x=str(x), y=str(y), **{
            'font-family': 'Segoe UI', 'font-size': str(size), 'fill': color,
            'font-weight': 'bold' if bold else 'normal'})
        node.text = value

    def rect(self, x, y, w, h, fill, stroke='none'):
        ET.SubElement(self.root, f'{{{SVG}}}rect', id=f'overview-rect-{len(self.root)}', x=str(x), y=str(y), width=str(w), height=str(h),
                      fill=fill, stroke=stroke, **{'stroke-width': '1'})

    def image(self, condition, index, x, y, size):
        ET.SubElement(self.root, f'{{{SVG}}}image', id=f'overview-image-{len(self.root)}', x=str(x), y=str(y), width=str(size), height=str(size),
                      href=f'../images/cifar10c-overview-{condition}-id{50000+index}.png')

    def write(self, path):
        self.tree.write(path, encoding='utf-8', xml_declaration=True)


def author_rq_page(workspace, paragraph):
    """Revise slide 2 only; also usable on the current 20-slide native deck."""
    directory = workspace / 'authoring-svg-flat'
    for path in ASSETS.glob('cifar10c-overview-*.png'):
        shutil.copy2(path, workspace/'images'/path.name)
    page = Page(directory/'slide_02.svg', keep_chrome=True)
    # Preserve native header/footer identities; change only the title's text.
    for node in page.root.iter(f'{{{SVG}}}tspan'):
        if node.text in ('Confident mistakes motivate selective prediction',
                         'CIFAR-10-C: same images and labels, different corruptions'):
            node.text = 'Research question: reliability under image corruption'
    page.text('Can one model identify unreliable predictions under corruption', 48, 150, 29, bold=True)
    page.text('as well as a three-member ensemble, using one forward pass?', 48, 196, 29, bold=True)
    page.text('Change the image, keep its label: train on clean CIFAR-10, test on CIFAR-10-C.', 48, 236, 22, '#475569')
    page.rect(48, 250, 568, 104, '#ECFDF5', '#CBD5E1')
    page.rect(640, 250, 592, 104, '#EFF6FF', '#CBD5E1')
    page.text('TRAIN: clean CIFAR-10', 68, 282, 26, '#059669', True)
    page.text('Train 38,992 / Val 3,901; groups kept apart', 68, 317, 19)
    page.text('Clean Val selects checkpoints and calibrates scores', 68, 344, 17, '#475569')
    page.text('TEST ONLY: CIFAR-10-C', 660, 282, 26, '#2563EB', True)
    page.text('Corrupted views of the 10,000 CIFAR-10 test images', 660, 317, 19)
    page.text('Used for evaluation; no corruption inputs in training', 660, 344, 17, '#475569')
    page.text('32 × 32 RGB  |  10 classes  |  10,000 test originals  |  Labels stay unchanged', 48, 380, 20, '#475569')
    for x, condition, title in zip((48, 184, 320, 456, 592),
                                  ('clean', 'gaussian_noise-3', 'motion_blur-3', 'fog-3', 'jpeg_compression-3'),
                                  ('Clean', 'Gaussian noise', 'Motion blur', 'Fog', 'JPEG')):
        page.image(condition, 89, x, 397, 92)
        page.text(title, x, 516, 17, width=128)
    page.text('Same truck #50089; four official severity-3 views', 48, 543, 17, '#475569')
    page.rect(744, 397, 488, 142, '#F8FAFC', '#CBD5E1')
    page.text('What counts as an error?', 764, 426, 23, bold=True)
    page.text('Predicted class differs from the true label', 764, 459, 19)
    page.text('Pixel corruption leaves the label unchanged', 764, 491, 19)
    page.text('Same originals recur across test conditions', 764, 523, 19, '#475569')
    page.rect(48, 553, 568, 91, '#EFF6FF', '#CBD5E1')
    page.rect(640, 553, 592, 91, '#ECFDF5', '#CBD5E1')
    page.text('Historical: development diagnostics', 68, 578, 21, '#2563EB', True)
    page.text('Gaussian noise · Motion blur · Fog · JPEG', 68, 607, 19)
    page.text('4 types × severities 1 / 3 / 5 = 12 conditions', 68, 635, 17, '#475569')
    page.text('Confirmatory: after model freeze', 660, 578, 21, '#059669', True)
    page.text('Shot noise · Defocus blur · Frost · Elastic', 660, 607, 19)
    page.text('4 types × severities 1 / 3 / 5 = 12 conditions', 660, 635, 17, '#475569')
    page.text('risk@90: error among accepted 90%  |  AUROC: error ranking  |  ECE: calibration  |  Details: A9', 48, 665, 19)
    page.write(directory/'slide_02.svg')
    (workspace/'notes/slide_02.md').write_text(paragraph+'\n', encoding='utf-8')


def author(workspace, paragraphs):
    directory = workspace / 'authoring-svg-flat'
    author_rq_page(workspace, paragraphs[1])

    page = Page(directory/'slide_08.svg', keep_chrome=True)
    for left, index, header, lines in (
        (48, 89, 'Truck #50089: corrected', ('Plain MSP: frog 99.3% (wrong)', 'SURE: frog 74.7% (wrong)',
                                          'Clean-APR: truck 98.0% (correct)', 'Combined score: accepted at 90%')),
        (640, 28, 'Truck #50028: still wrong, rejected', ('Plain MSP: frog 96.5% (wrong)', 'SURE: frog 58.6% (wrong)',
                                                         'Clean-APR: bird 31.3% (wrong)', 'Combined score: risk percentile 96.1%'))):
        page.text(header, left, 164, 26, '#059669' if index==89 else '#DC2626', True)
        page.image('clean', index, left+44, 196, 166)
        page.image('gaussian_noise-3', index, left+280, 196, 166)
        page.text('Clean: true truck', left+44, 392, 21)
        page.text('Gaussian noise 3', left+280, 392, 21)
        page.rect(left, 420, 568, 205, '#F8FAFC', '#CBD5E1')
        for j, line in enumerate(lines):
            page.text(line, left+20, 457+j*41, 23,
                      '#059669' if j==2 and index==89 else '#DC2626' if j==2 else '#0F2537', j==2)
    page.text('Source labels remain truck. Rejection flags an error; it does not correct the class.', 48, 657, 21, '#475569')
    page.write(directory/'slide_08.svg')
    source = directory/'slide_11.svg'
    text = source.read_text(encoding='utf-8').replace(
        'Backup: A1 Scores | A2 Conditions | A3 Fixed-answer | A4 Ablations | A5 Compute | A6 Blind | A7 Round 28 | A8 Label noise',
        'Backup: A1 Scores | A2 Conditions | A3 Fixed-answer | A4 Ablations | A5 Compute | A6 Blind | A7 Round 28 | A8 Label noise | A9 Data')
    source.write_text(text, encoding='utf-8')

    page = Page(directory/'slide_19.svg')
    page.rect(0, 0, 1280, 720, '#FFFFFF')
    page.rect(0, 0, 1280, 6, '#D97706')
    page.text('APPENDIX A9  |  CIFAR-10-C: CONDITIONS AND ERROR DEFINITIONS', 48, 35, 14, '#B45309', True)
    page.text('Eight selected corruption types; three severity levels', 48, 77, 29, bold=True)
    page.text('All thumbnails: truck #50089, original label truck. Top two rows show official severity 3.', 48, 113, 19, '#475569')
    for top, corruptions, group, color in ((145, HISTORICAL, 'Historical / development', '#2563EB'),
                                         (308, CONFIRMATORY, 'Confirmatory / after freeze', '#059669')):
        page.text(group, 48, top+20, 21, color, True)
        for x, corruption in zip((370, 576, 782, 988), corruptions):
            page.image(f'{corruption}-3', 89, x, top, 120)
            page.text(LABELS[corruption], x, top+148, 18, width=200)
    for x, condition, title in zip((48, 199, 350, 501), ('clean', 'gaussian_noise-1', 'gaussian_noise-3', 'gaussian_noise-5'),
                                  ('Clean', 'Gaussian 1', 'Gaussian 3', 'Gaussian 5')):
        page.image(condition, 89, x, 483, 108)
        page.text(title, x, 617, 18, width=150)
    page.text('Error types in this study', 712, 505, 24, bold=True)
    page.text('Misclassification: class differs from the true label', 712, 540, 19)
    page.text('Confident error: wrong class with high MSP', 712, 572, 19)
    page.text('Selective error: wrong class among accepted views', 712, 604, 19)
    page.text('Corrupted image ≠ wrong label (CIFAR-10N: A8)', 712, 636, 19, '#475569')
    page.text('Each group: 4 types × 3 severities × 10,000 views. Same originals recur; not independent images.', 48, 664, 19, '#475569')
    page.rect(48, 682, 1184, 1, '#CBD5E1')
    page.text('Source: Hendrycks & Dietterich (ICLR 2019); official CIFAR-10-C arrays; frozen Round 27 protocol', 48, 704, 12, '#475569')
    page.text('A9', 1200, 704, 12, '#1E3A5F', True)
    page.write(directory/'appendix_cifar10c.svg')
    (workspace/'notes/appendix_cifar10c.md').write_text(
        'These are official corruptions of the same CIFAR-10 truck, with the original label unchanged. '
        'Historical Gaussian noise, motion blur, fog and JPEG compression guided development; shot noise, defocus blur, frost and elastic transform formed the later confirmatory test. '
        'We used severities one, three and five, giving twelve conditions in each group with repeated test originals. '
        'A classification error is a predicted class different from the original label; a confident error additionally has high softmax confidence, and selective risk counts errors among accepted predictions. '
        'These image examples describe the dataset and selected cases, not a new model evaluation or independent proof of a mechanism.\n', encoding='utf-8')
    (workspace/'page_plan.json').write_text(json.dumps({'schema':'ppt-master.roundtrip-page-plan.v1', 'pages':[
        *[{'source_slide':i} for i in range(1,20)], {'source_slide':19, 'svg':'appendix_cifar10c.svg'}]}, indent=2)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--use-saved-evidence', action='store_true', help='Reuse tracked PNGs and evidence without local datasets.')
    parser.add_argument('--rq-page-only', action='store_true', help='Update only slide 2 and its notes in a current 20-slide round trip.')
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    assert workspace.is_relative_to(ROOT) and (workspace/'authoring-svg-flat/slide_19.svg').is_file()
    if args.rq_page_only:
        assert (workspace/'authoring-svg-flat/slide_20.svg').is_file()
    evidence = read(EVIDENCE) if args.use_saved_evidence else extract_images()
    for item in evidence['assets']:
        assert digest(ROOT/item['file']) == item['sha256']
    paragraphs, words = update_script()
    if args.rq_page_only:
        author_rq_page(workspace, paragraphs[1])
    else:
        author(workspace, paragraphs)
    print(json.dumps({'status':'authored','slides':20,'main_slides':11,'spoken_words':words,
                      'pixel_verified_assets':len(evidence['assets']),
                      'edited_slides': [2] if args.rq_page_only else [2, 8, 11, 20],
                      'new_model_evaluation':False}))


if __name__ == '__main__':
    main()
