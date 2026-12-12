"""Serialize an Artifact Tool draft through desktop PowerPoint without a window."""

import argparse
import copy
import io
import posixpath
import re
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

import pythoncom
import win32com.client


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--slides', type=int, default=18)
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    if not source.is_relative_to(ROOT) or not output.is_relative_to(ROOT):
        raise ValueError('Draft and output must stay inside the project.')
    if output.exists() or source == output:
        raise FileExistsError('Native save requires a fresh output path.')
    with zipfile.ZipFile(source) as package:
        expected_hidden = [
            ET.fromstring(package.read(f'ppt/slides/slide{i}.xml')).get('show', '1') == '0'
            for i in range(1, args.slides + 1)
        ]
    pythoncom.CoInitialize()
    app = deck = None
    try:
        app = win32com.client.DispatchEx('PowerPoint.Application')
        deck = app.Presentations.Open2007(str(source), True, False, False, True)
        if deck.Slides.Count != args.slides:
            raise ValueError('Native import changed the slide count.')
        for index, hidden in enumerate(expected_hidden, 1):
            deck.Slides.Item(index).SlideShowTransition.Hidden = -1 if hidden else 0
        deck.SaveAs(str(output), 24)
    finally:
        if deck is not None:
            deck.Close()
        if app is not None and app.Presentations.Count == 0:
            app.Quit()
        pythoncom.CoUninitialize()
    # Preserve chart data and formulas while making the generated workbook's font explicit.
    spreadsheet_ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    ET.register_namespace('', spreadsheet_ns)
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(output.read_bytes())) as package, zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as patched:
        for item in package.infolist():
            data = package.read(item.filename)
            if item.filename.startswith('ppt/charts/chart') and item.filename.endswith('.xml'):
                chart_ns = 'http://schemas.openxmlformats.org/drawingml/2006/chart'
                drawing_ns = 'http://schemas.openxmlformats.org/drawingml/2006/main'
                ET.register_namespace('c', chart_ns)
                ET.register_namespace('a', drawing_ns)
                chart = ET.fromstring(data)
                # PowerPoint expands binary floats in caches; use the exact worksheet decimals.
                rel_path = posixpath.join(posixpath.dirname(item.filename), '_rels', posixpath.basename(item.filename) + '.rels')
                relations = ET.fromstring(package.read(rel_path))
                embedding = next(rel.get('Target') for rel in relations if rel.get('Type', '').endswith('/package'))
                embedding_path = posixpath.normpath(posixpath.join(posixpath.dirname(item.filename), embedding))
                with zipfile.ZipFile(io.BytesIO(package.read(embedding_path))) as workbook:
                    sheet = ET.fromstring(workbook.read('xl/worksheets/sheet1.xml'))
                    cells = {cell.get('r'): cell.findtext(f'{{{spreadsheet_ns}}}v')
                             for cell in sheet.findall(f'.//{{{spreadsheet_ns}}}c')}
                for reference in chart.findall(f'.//{{{chart_ns}}}numRef'):
                    formula = reference.findtext(f'{{{chart_ns}}}f')
                    match = re.fullmatch(r"[^!]+!\$([A-Z]+)\$(\d+):\$([A-Z]+)\$(\d+)", formula or '')
                    if match is None or match[1] != match[3]:
                        raise ValueError('Expected a generated single-column chart range.')
                    for point in reference.findall(f'{{{chart_ns}}}numCache/{{{chart_ns}}}pt'):
                        address = f'{match[1]}{int(match[2]) + int(point.get("idx"))}'
                        point.find(f'{{{chart_ns}}}v').text = cells[address]
                labels = chart.findall(f'.//{{{chart_ns}}}dLbls')
                styled = next((label.find(f'{{{chart_ns}}}txPr') for label in labels
                               if label.find(f'{{{chart_ns}}}txPr') is not None), None)
                for label in labels:
                    if label.find(f'{{{chart_ns}}}txPr') is None and styled is not None:
                        # Group defaults need the same font as the already styled series labels.
                        label.insert(0, copy.deepcopy(styled))
                data = ET.tostring(chart, encoding='utf-8', xml_declaration=True)
            if item.filename.startswith('ppt/embeddings/') and item.filename.endswith('.xlsx'):
                workbook_buffer = io.BytesIO()
                with zipfile.ZipFile(io.BytesIO(data)) as workbook, zipfile.ZipFile(workbook_buffer, 'w', zipfile.ZIP_DEFLATED) as updated:
                    for part in workbook.infolist():
                        content = workbook.read(part.filename)
                        if part.filename == 'xl/styles.xml':
                            styles = ET.fromstring(content)
                            for face in styles.findall(f'.//{{{spreadsheet_ns}}}fonts/{{{spreadsheet_ns}}}font'):
                                name = face.find(f'{{{spreadsheet_ns}}}name')
                                if name is None:
                                    name = ET.SubElement(face, f'{{{spreadsheet_ns}}}name')
                                name.set('val', 'Segoe UI')
                            content = ET.tostring(styles, encoding='utf-8', xml_declaration=True)
                        updated.writestr(copy.copy(part), content)
                data = workbook_buffer.getvalue()
            patched.writestr(copy.copy(item), data)
    output.write_bytes(buffer.getvalue())
    # Ordinary read-only opening must work on the serialized file.
    app = deck = None
    pythoncom.CoInitialize()
    try:
        app = win32com.client.DispatchEx('PowerPoint.Application')
        deck = app.Presentations.Open(str(output), True, False, False)
        if deck.Slides.Count != args.slides:
            raise ValueError('Serialized output changed the slide count.')
    finally:
        if deck is not None:
            deck.Close()
        if app is not None and app.Presentations.Count == 0:
            app.Quit()
        pythoncom.CoUninitialize()


if __name__ == '__main__':
    main()
