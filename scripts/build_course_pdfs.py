"""Typeset course Markdown sources as four readable PDFs in an isolated tool environment."""

import argparse
import html
import json
import re
from pathlib import Path

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, LongTable, Paragraph, SimpleDocTemplate, Spacer, TableStyle


def inline(text):
    text = text.replace('\u2212', '-').replace('\u2013', '-').replace('\u2014', '-').replace('\u2011', '-')
    text = html.escape(text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'`([^`]+)`', r'<font name="Courier">\1</font>', text)
    text = re.sub(r'(https?://[^\s<]+)', r'<link href="\1" color="#1F5A85">原文链接</link>', text)
    return text


def build_pdf(source, target, styles):
    if target.exists():
        raise FileExistsError(f'Output already exists: {target}')
    width = A4[0]-104
    story, paragraph = [], []
    lines = source.read_text(encoding='utf-8').splitlines()
    index = 0

    def flush():
        if paragraph:
            story.append(Paragraph(inline(''.join(paragraph)), styles['body']))
            paragraph.clear()

    def image_flow(markup, maximum_width=width):
        match = re.fullmatch(r'!\[([^]]*)\]\(([^)]+)\)', markup.strip())
        path = (source.parent/match.group(2)).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        flow = Image(str(path))
        scale = min(maximum_width/flow.imageWidth, 425/flow.imageHeight)
        flow.drawWidth, flow.drawHeight = flow.imageWidth*scale, flow.imageHeight*scale
        return flow

    while index < len(lines):
        line = lines[index].strip()
        if not line:
            flush()
            index += 1
            continue
        if line.startswith('#'):
            flush()
            level = len(line)-len(line.lstrip('#'))
            story.append(Paragraph(inline(line[level:].strip()), styles['title' if level == 1 else 'heading']))
        elif line.startswith('```'):
            flush()
            index += 1
            while index < len(lines) and not lines[index].startswith('```'):
                # CJK wrapping also breaks long command lines without tiny type.
                story.append(Paragraph(html.escape(lines[index]), styles['code']))
                index += 1
            story.append(Spacer(1, 8))
        elif line.startswith('|'):
            flush()
            rows = []
            while index < len(lines) and lines[index].strip().startswith('|'):
                cells = [cell.strip() for cell in lines[index].strip().split('|')[1:-1]]
                if not all(re.fullmatch(r':?-+:?', cell) for cell in cells):
                    rows.append(cells)
                index += 1
            if any(len(row) != len(rows[0]) for row in rows):
                raise ValueError('Markdown table column count differs.')
            weights = [max(8, min(40, max(sum(2 if ord(c) > 127 else 1 for c in row[j]) for row in rows)))
                       for j in range(len(rows[0]))]
            column_widths = [width*w/sum(weights) for w in weights]
            rendered = []
            for row in rows:
                rendered.append([image_flow(cell, min(100, column_widths[j]-12)) if cell.startswith('![')
                                 else Paragraph(inline(cell), styles['table']) for j, cell in enumerate(row)])
            table = LongTable(rendered, colWidths=column_widths, repeatRows=1, hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#EDF3F8')),
                                       ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 6),
                                       ('RIGHTPADDING', (0, 0), (-1, -1), 6), ('TOPPADDING', (0, 0), (-1, -1), 7),
                                       ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
                                       ('LINEBELOW', (0, 0), (-1, 0), .6, colors.HexColor('#527084')),
                                       ('LINEBELOW', (0, 1), (-1, -1), .25, colors.HexColor('#CBD5E1'))]))
            story.extend([table, Spacer(1, 12)])
            continue
        elif line.startswith('!['):
            flush()
            image = image_flow(line)
            next_index = index+1
            while next_index < len(lines) and not lines[next_index].strip():
                next_index += 1
            if next_index < len(lines) and re.match(r'^图\d', lines[next_index].strip()):
                caption = Paragraph(inline(lines[next_index].strip()), styles['caption'])
                story.append(KeepTogether([image, Spacer(1, 6), caption, Spacer(1, 12)]))
                index = next_index
            else:
                story.extend([image, Spacer(1, 10)])
        elif line.startswith('- '):
            flush()
            story.append(Paragraph(inline(line[2:]), styles['bullet'], bulletText='-'))
        elif re.match(r'^\d+\.\s+', line):
            flush()
            number, content = line.split('. ', 1)
            story.append(Paragraph(inline(content), styles['bullet'], bulletText=f'{number}.'))
        else:
            paragraph.append(line)
        index += 1
    flush()
    title = lines[0].lstrip('# ').strip()

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont('Chinese', 8)
        canvas.setFillColor(colors.HexColor('#52616F'))
        canvas.drawString(52, 28, 'ECE4450J - 技术稿，署名信息待确认')
        canvas.drawRightString(A4[0]-52, 28, str(document.page))
        canvas.restoreState()

    document = SimpleDocTemplate(str(target), pagesize=A4, leftMargin=52, rightMargin=52,
                                 topMargin=48, bottomMargin=48, title=title, author='ECE4450J Project Team')
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return len(PdfReader(target).pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/course-materials/pdf'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont('Chinese', 'C:/Windows/Fonts/simsun.ttc', subfontIndex=0))
    pdfmetrics.registerFont(TTFont('ChineseBold', 'C:/Windows/Fonts/simhei.ttf'))
    pdfmetrics.registerFontFamily('Chinese', normal='Chinese', bold='ChineseBold', italic='Chinese', boldItalic='ChineseBold')
    styles = {
        'title': ParagraphStyle('Title', fontName='ChineseBold', fontSize=20, leading=27, spaceAfter=16, keepWithNext=True),
        'heading': ParagraphStyle('Heading', fontName='ChineseBold', fontSize=13.5, leading=20, spaceBefore=12, spaceAfter=7, keepWithNext=True),
        'body': ParagraphStyle('Body', fontName='Chinese', fontSize=10.5, leading=16, spaceAfter=8, wordWrap='CJK', alignment=TA_LEFT),
        'table': ParagraphStyle('Table', fontName='Chinese', fontSize=9.5, leading=13, wordWrap='CJK'),
        'caption': ParagraphStyle('Caption', fontName='Chinese', fontSize=9.5, leading=14, alignment=TA_CENTER, wordWrap='CJK'),
        'bullet': ParagraphStyle('Bullet', fontName='Chinese', fontSize=10.5, leading=16, spaceAfter=6, leftIndent=12, bulletIndent=0, wordWrap='CJK'),
        'code': ParagraphStyle('Code', fontName='Courier', fontSize=8, leading=12, spaceAfter=3, wordWrap='CJK'),
    }
    pages = {name: build_pdf(Path('docs/course')/f'{name}.md', args.output/f'{name}.pdf', styles)
             for name in ('proposal', 'baseline-checkpoint', 'final-report', 'ai-use-statement')}
    (args.output/'page-counts.json').write_text(json.dumps(pages, indent=2)+'\n')
    print(json.dumps({'output': str(args.output), 'pages': pages}, indent=2))


if __name__ == '__main__':
    main()
