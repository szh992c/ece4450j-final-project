"""Typeset course Markdown sources as readable PDFs and enforce a one-page proposal."""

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
from reportlab.platypus import Image, KeepTogether, LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, TableStyle


def inline(text, english=False):
    text = text.replace('\u2212', '-').replace('\u2013', '-').replace('\u2014', '-').replace('\u2011', '-')
    text = html.escape(text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'`([^`]+)`', r'<font name="Courier">\1</font>', text)
    text = re.sub(r'\[([^]]+)\]\(([^)]+)\)', r'\1', text)
    label = 'source' if english else '原文链接'
    text = re.sub(r'(https?://[^\s<]+)', rf'<link href="\1" color="#1F5A85">{label}</link>', text)
    return text


def build_pdf(source, target, styles, english=False):
    if target.exists():
        raise FileExistsError(f'Output already exists: {target}')
    width = A4[0] - (88 if english else 104)
    story, paragraph = [], []
    lines = source.read_text(encoding='utf-8').splitlines()
    index = 0

    def flush():
        if paragraph:
            separator = ' ' if english else ''
            story.append(Paragraph(inline(separator.join(paragraph), english), styles['body']))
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
        if line == '<!-- pagebreak -->':
            flush()
            story.append(PageBreak())
        elif line.startswith('#'):
            flush()
            level = len(line)-len(line.lstrip('#'))
            story.append(Paragraph(inline(line[level:].strip(), english), styles['title' if level == 1 else 'heading']))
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
            weights = []
            for j in range(len(rows[0])):
                content_weight = max(sum(2 if ord(c) > 127 else 1 for c in row[j]) for row in rows)
                longest_word = max((len(word) for row in rows for word in row[j].split()), default=0)
                weights.append(max(8, min(40, max(content_weight, longest_word + 2))))
            column_widths = [width*w/sum(weights) for w in weights]
            rendered = []
            for row in rows:
                rendered.append([image_flow(cell, min(100, column_widths[j]-12)) if cell.startswith('![')
                                 else Paragraph(inline(cell, english), styles['table']) for j, cell in enumerate(row)])
            table = LongTable(rendered, colWidths=column_widths, repeatRows=1, hAlign='LEFT')
            vertical_padding = 5 if english else 7
            table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#EDF3F8')),
                                       ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 6),
                                       ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                                       ('TOPPADDING', (0, 0), (-1, -1), vertical_padding),
                                       ('BOTTOMPADDING', (0, 0), (-1, -1), vertical_padding),
                                       ('LINEBELOW', (0, 0), (-1, 0), .6, colors.HexColor('#527084')),
                                       ('LINEBELOW', (0, 1), (-1, -1), .25, colors.HexColor('#CBD5E1'))]))
            # Keep short text tables together; long/image tables may span pages.
            if len(rows) <= 6 and not any(cell.startswith('![') for row in rows for cell in row):
                block = [table, Spacer(1, 12)]
                if story and isinstance(story[-1], Paragraph) and story[-1].style.name == styles['table_caption'].name:
                    block.insert(0, story.pop())
                    if story and isinstance(story[-1], Paragraph) and story[-1].style.name == styles['heading'].name:
                        block.insert(0, story.pop())
                story.append(KeepTogether(block))
            else:
                story.extend([table, Spacer(1, 12)])
            continue
        elif line.startswith('!['):
            flush()
            image = image_flow(line)
            next_index = index+1
            while next_index < len(lines) and not lines[next_index].strip():
                next_index += 1
            if next_index < len(lines) and re.match(r'^(?:图\d|Figure \d+\.)', lines[next_index].strip()):
                caption = Paragraph(inline(lines[next_index].strip(), english), styles['caption'])
                block = [image, Spacer(1, 6), caption, Spacer(1, 12)]
                if story and isinstance(story[-1], Paragraph) and story[-1].style.name == styles['heading'].name:
                    block.insert(0, story.pop())
                story.append(KeepTogether(block))
                index = next_index
            else:
                story.extend([image, Spacer(1, 10)])
        elif re.match(r'^(?:表\d+[.．]|Table \d+\.)', line):
            flush()
            story.append(Paragraph(inline(line, english), styles['table_caption']))
        elif line.startswith('- '):
            flush()
            story.append(Paragraph(inline(line[2:], english), styles['bullet'], bulletText='-'))
        elif re.match(r'^\d+\.\s+', line):
            flush()
            number, content = line.split('. ', 1)
            story.append(Paragraph(inline(content, english), styles['bullet'], bulletText=f'{number}.'))
        else:
            paragraph.append(line)
        index += 1
    flush()
    title = lines[0].lstrip('# ').strip()
    metadata = json.loads(Path('docs/course/course-metadata.json').read_text(encoding='utf-8'))
    has_members = bool(metadata.get('members'))
    team_names = ' / '.join(member['name'] for member in metadata.get('members', []))

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont('English' if english else 'Chinese', 8)
        canvas.setFillColor(colors.HexColor('#52616F'))
        footer_text = (f'ECE4450J. {team_names}.' if has_members else 'ECE4450J. Team details pending.') if english else (
            f'ECE4450J - {team_names}' if has_members else 'ECE4450J - 技术稿，署名信息待确认')
        canvas.drawString(52, 28, footer_text)
        canvas.drawRightString(A4[0]-52, 28, str(document.page))
        canvas.restoreState()

    margin = 44 if english else 52
    vertical_margin = 38 if english else 48
    document = SimpleDocTemplate(str(target), pagesize=A4, leftMargin=margin, rightMargin=margin,
                                 topMargin=vertical_margin, bottomMargin=vertical_margin, title=title,
                                 author=team_names or 'ECE4450J Project Team')
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return len(PdfReader(target).pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/course-materials/pdf'))
    parser.add_argument('--sources', nargs='+', default=['proposal', 'baseline-checkpoint', 'final-report', 'ai-use-statement'],
                        choices=['proposal', 'baseline-checkpoint', 'final-report', 'ai-use-statement',
                                 'individual-contributions', 'eda-and-corruption-cases', 'presentation'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont('Chinese', 'C:/Windows/Fonts/simsun.ttc', subfontIndex=0))
    pdfmetrics.registerFont(TTFont('ChineseBold', 'C:/Windows/Fonts/simhei.ttf'))
    pdfmetrics.registerFontFamily('Chinese', normal='Chinese', bold='ChineseBold', italic='Chinese', boldItalic='ChineseBold')
    pdfmetrics.registerFont(TTFont('English', 'C:/Windows/Fonts/times.ttf'))
    pdfmetrics.registerFont(TTFont('EnglishBold', 'C:/Windows/Fonts/timesbd.ttf'))
    pdfmetrics.registerFontFamily('English', normal='English', bold='EnglishBold', italic='English', boldItalic='EnglishBold')
    styles = {
        'title': ParagraphStyle('Title', fontName='ChineseBold', fontSize=20, leading=27, spaceAfter=16, keepWithNext=True),
        'heading': ParagraphStyle('Heading', fontName='ChineseBold', fontSize=13.5, leading=20, spaceBefore=12, spaceAfter=7, keepWithNext=True),
        'body': ParagraphStyle('Body', fontName='Chinese', fontSize=10.5, leading=16, spaceAfter=8,
                               wordWrap='CJK', alignment=TA_LEFT, allowWidows=0),
        'table': ParagraphStyle('Table', fontName='Chinese', fontSize=9.5, leading=13, wordWrap='CJK'),
        'caption': ParagraphStyle('Caption', fontName='Chinese', fontSize=9.5, leading=14, alignment=TA_CENTER, wordWrap='CJK'),
        'table_caption': ParagraphStyle('TableCaption', fontName='Chinese', fontSize=10.5, leading=16,
                                       spaceAfter=8, wordWrap='CJK', keepWithNext=True),
        'bullet': ParagraphStyle('Bullet', fontName='Chinese', fontSize=10.5, leading=16, spaceAfter=6, leftIndent=12, bulletIndent=0, wordWrap='CJK'),
        'code': ParagraphStyle('Code', fontName='Courier', fontSize=8, leading=12, spaceAfter=3, wordWrap='CJK'),
    }
    pages = {}
    for name in args.sources:
        source = Path('docs/course')/f'{name}.md'
        english = not re.search(r'[\u3400-\u9fff]', source.read_text(encoding='utf-8'))
        chosen = {key: ParagraphStyle(f'{name}-{key}', parent=value) for key, value in styles.items()}
        if name == 'proposal':
            for key, updates in {'title': {'fontSize': 17, 'leading': 22, 'spaceAfter': 9},
                                 'heading': {'fontSize': 12, 'leading': 16, 'spaceBefore': 7, 'spaceAfter': 5},
                                 'body': {'fontSize': 10, 'leading': 14, 'spaceAfter': 6},
                                 'table': {'fontSize': 9, 'leading': 12},
                                 'bullet': {'fontSize': 10, 'leading': 14, 'spaceAfter': 4}}.items():
                for field, value in updates.items():
                    setattr(chosen[key], field, value)
        if english:
            for key, style in chosen.items():
                if key != 'code':
                    style.fontName = 'EnglishBold' if key in ('title', 'heading') else 'English'
                    style.wordWrap = None
            chosen['body'].leading = 14.5
            chosen['body'].spaceAfter = 7
        if english and name == 'proposal':
            for key, updates in {'title': {'fontSize': 17, 'leading': 20, 'spaceAfter': 7},
                                 'heading': {'fontSize': 11.5, 'leading': 14, 'spaceBefore': 6, 'spaceAfter': 4},
                                 'body': {'fontSize': 10.5, 'leading': 12.5, 'spaceAfter': 5},
                                 'table': {'fontSize': 9.5, 'leading': 11.5},
                                 'bullet': {'fontSize': 10.5, 'leading': 12.5, 'spaceAfter': 5}}.items():
                for field, value in updates.items():
                    setattr(chosen[key], field, value)
        pages[name] = build_pdf(source, args.output/f'{name}.pdf', chosen, english=english)
        if name == 'proposal' and pages[name] != 1:
            raise ValueError(f'Proposal must fit on exactly one A4 page; generated {pages[name]} pages.')
    (args.output/'page-counts.json').write_text(json.dumps(pages, indent=2)+'\n')
    print(json.dumps({'output': str(args.output), 'pages': pages}, indent=2))


if __name__ == '__main__':
    main()
