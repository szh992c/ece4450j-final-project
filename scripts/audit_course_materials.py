"""Verify the final PDFs and native chart data against the saved experiment records."""

import csv
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent.parent
COURSE = ROOT / 'outputs/course-materials'
NS = {'c': 'http://schemas.openxmlformats.org/drawingml/2006/chart'}


def main():
    data = json.loads((COURSE/'course-data.json').read_text(encoding='utf-8'))
    for filename, digest in data['source_sha256'].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == digest
    for case in data['cases']:
        assert hashlib.sha256(Path(case['image']).read_bytes()).hexdigest() == case['image_sha256']
    pages = {}
    for name, expected in [('proposal', 2), ('baseline-checkpoint', 2), ('final-report', 8), ('ai-use-statement', 1)]:
        reader = PdfReader(COURSE/'deliverables'/f'{name}.pdf')
        assert len(reader.pages) == expected
        text = '\n'.join(page.extract_text() for page in reader.pages)
        assert '\ufffd' not in text and len(text) > 500
        if name == 'final-report':
            for method in data['methods']:
                assert f"{data['metrics']['clean']['methods'][method]['error_auroc']:.6f}" in text
                assert f"{data['macro']['methods'][method]['error_auroc']:.6f}" in text
            assert '-0.000361' in text and '0.000301' in text
        pages[name] = len(reader.pages)

    methods = data['methods']
    kinds = ['gaussian_noise', 'motion_blur', 'fog', 'jpeg_compression']
    expected_charts = []
    for domain in (data['metrics']['clean']['methods'], data['macro']['methods']):
        expected_charts.append([(None, [domain[m]['error_auroc'] for m in methods])])
    expected_charts.append([(None, [data['metrics'][c]['methods']['RM-Augmented']['error_auroc'] -
                                    data['metrics'][c]['methods']['RM-Clean']['error_auroc']
                                    for c in data['conditions'][1:]])])
    expected_charts.append([(None, [data['metrics'][f'{kind}-{s}']['accuracy'] for s in (1, 3, 5)]) for kind in kinds])
    for kind in kinds:
        expected_charts.append([(None, [data['metrics'][f'{kind}-{s}']['methods'][m]['ece_15_bins'] for s in (1, 3, 5)])
                                for m in ('MSP', 'RM-Clean', 'RM-Augmented')])
    # Independently read native curve points from the authoritative CSVs.
    for condition in ('clean', 'gaussian_noise-3', 'motion_blur-3', 'fog-3'):
        series = {m: ([], []) for m in methods}
        filename = ROOT/'outputs/final-experiments-20261114-235920-226123'/condition/'risk-coverage.csv'
        with filename.open(newline='', encoding='utf-8') as handle:
            for row in csv.DictReader(handle):
                if row['method'] in series:
                    x, y = series[row['method']]
                    x.append(float(row['coverage']))
                    y.append(float(row['risk']))
        assert all(len(x) == len(y) == 10000 for x, y in series.values())
        expected_charts.append([series[m] for m in methods])

    maximum_error, verified_numbers = 0., 0
    with zipfile.ZipFile(COURSE/'deliverables/presentation.pptx') as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        slides = [n for n in names if n.startswith('ppt/slides/slide') and n.endswith('.xml')]
        native_tables = sum(archive.read(n).count(b'<a:tbl>') for n in slides)
        assert len(slides) == 20 and native_tables == 6
        chart_files = sorted((n for n in names if re.fullmatch(r'chart\d+\.xml', Path(n).name)),
                             key=lambda n: int(Path(n).stem.removeprefix('chart')))
        assert len(chart_files) == len(expected_charts) == 12
        workbooks = [n for n in names if n.startswith('ppt/embeddings/') and n.endswith('.xlsx')]
        assert len(workbooks) == 12
        for filename, expected_series in zip(chart_files, expected_charts):
            root = ET.fromstring(archive.read(filename))
            actual_series = root.findall('.//c:ser', NS)
            assert len(actual_series) == len(expected_series)
            for actual, (expected_x, expected_y) in zip(actual_series, expected_series):
                paths = [('c:yVal', expected_y), ('c:xVal', expected_x)] if expected_x is not None else [('c:val', expected_y)]
                for container, expected in paths:
                    values = [float(n.text) for n in actual.findall(f'{container}/c:numRef/c:numCache/c:pt/c:v', NS)]
                    assert len(values) == len(expected), (filename, container)
                    for a, b in zip(values, expected):
                        error = abs(a-b)
                        assert error <= 1e-14, (filename, a, b)
                        maximum_error = max(maximum_error, error)
                        verified_numbers += 1
    result = {'pdf_pages': pages, 'slides': 20, 'native_tables': 6, 'native_charts': 12,
              'embedded_workbooks': 12, 'curve_points': 160000, 'verified_chart_numbers': verified_numbers,
              'maximum_chart_absolute_error': maximum_error, 'original_data_unchanged': True}
    (COURSE/'review/content-audit.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
