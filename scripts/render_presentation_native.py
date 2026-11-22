"""Read-only PowerPoint rendering, including hidden appendix pages."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import pythoncom
import win32com.client
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bounded(path):
    value = Path(path).resolve()
    if not value.is_relative_to(ROOT) or value == ROOT:
        raise ValueError('Input and output must stay inside the project workspace.')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--slides', type=int, default=12)
    args = parser.parse_args()
    source, output = bounded(args.input), bounded(args.output)
    original = digest(source)
    output.mkdir(parents=True, exist_ok=False)
    pythoncom.CoInitialize()
    app = deck = None
    try:
        app = win32com.client.DispatchEx('PowerPoint.Application')
        deck = app.Presentations.Open(str(source), True, False, False)
        if deck.Slides.Count != args.slides:
            raise ValueError('Unexpected slide count.')
        frames, text_frames, tables = [], [], []
        for index in range(1, args.slides+1):
            slide = deck.Slides.Item(index)
            frame = output / f'slide-{index:02}.png'
            slide.Export(str(frame), 'PNG', 1600, 900)
            frames.append({'page': index, 'path': frame.relative_to(ROOT).as_posix(),
                           'sha256': digest(frame)})
            # This is a diagnostic, not a substitute for inspecting the pages.
            def inspect(shapes):
                for k in range(1, shapes.Count+1):
                    shape = shapes.Item(k)
                    if shape.Type == 6:
                        inspect(shape.GroupItems)
                    elif shape.HasTable:
                        table = shape.Table
                        cells = []
                        for row in range(1, table.Rows.Count+1):
                            for column in range(1, table.Columns.Count+1):
                                cell = table.Cell(row, column).Shape
                                span = cell.TextFrame.TextRange
                                cells.append({'row': row, 'column': column,
                                    'text': span.Text, 'left': cell.Left, 'top': cell.Top,
                                    'width': cell.Width, 'height': cell.Height,
                                    'text_bound_width': span.BoundWidth,
                                    'text_bound_height': span.BoundHeight})
                        tables.append({'page': index, 'shape_id': shape.Id,
                            'left': shape.Left, 'top': shape.Top,
                            'width': shape.Width, 'height': shape.Height,
                            'rows': table.Rows.Count, 'columns': table.Columns.Count,
                            'cells': cells})
                    elif shape.HasTextFrame and shape.TextFrame.HasText:
                        span = shape.TextFrame.TextRange
                        text_frames.append({'page': index, 'shape_id': shape.Id,
                            'text': span.Text, 'left': shape.Left, 'top': shape.Top,
                            'width': shape.Width, 'height': shape.Height,
                            'text_bound_width': span.BoundWidth,
                            'text_bound_height': span.BoundHeight})
            inspect(slide.Shapes)
            print(f'PowerPoint: rendered {index}/{args.slides}', flush=True)
        pdf = output / 'presentation.pdf'
        deck.ExportAsFixedFormat(str(pdf), 2, 2, False, 1, 1, True, None, 1)
        if len(PdfReader(pdf).pages) != args.slides or digest(source) != original:
            raise ValueError('Export must retain every page and leave the source unchanged.')
        receipt = {'schema': 'presentation-native-readonly-render-v1', 'status': 'passed',
            'created_at': datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
            'renderer': 'Microsoft PowerPoint', 'version': app.Version,
            'source': source.relative_to(ROOT).as_posix(), 'source_sha256': original,
            'source_unchanged': True, 'read_only': True, 'with_window': False,
            'print_hidden_slides': True, 'pages': args.slides, 'slides': frames,
            'pdf': pdf.relative_to(ROOT).as_posix(), 'pdf_sha256': digest(pdf),
            'text_frame_diagnostics': text_frames, 'table_diagnostics': tables}
        (output/'render-receipt.json').write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        print(json.dumps({'status': 'passed', 'pages': args.slides,
                          'output': output.relative_to(ROOT).as_posix()}), flush=True)
    finally:
        if deck is not None:
            deck.Close()
        if app is not None and app.Presentations.Count == 0:
            app.Quit()
        pythoncom.CoUninitialize()


if __name__ == '__main__':
    main()
