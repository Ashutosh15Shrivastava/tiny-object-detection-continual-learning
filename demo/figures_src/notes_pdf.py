"""Speaker Notes.pdf: cover page, then per slide a picture and its notes (same layout as the 4 Dec version).
usage: python3 notes_pdf.py notes.pptx slide_png_dir out.pdf"""
import glob
import os
import re
import sys
from xml.sax.saxutils import escape
from pptx import Presentation
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, PageBreak, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle, KeepTogether)

pdfmetrics.registerFont(TTFont('DV', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('DVB', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily('DV', normal='DV', bold='DVB', italic='DV', boldItalic='DVB')

NAVY, TEAL, BODY, GREY = HexColor('#1B2430'), HexColor('#1F5F6B'), HexColor('#1B2430'), HexColor('#6B7280')
ST = {
    'kicker': ParagraphStyle('k', fontName='DVB', fontSize=9, textColor=TEAL, spaceAfter=4),
    'h0': ParagraphStyle('h0', fontName='DVB', fontSize=20, leading=25, textColor=NAVY, spaceAfter=6),
    'meta': ParagraphStyle('m', fontName='DV', fontSize=8, textColor=GREY, spaceAfter=26),
    'h2': ParagraphStyle('h2', fontName='DVB', fontSize=10.5, textColor=NAVY, spaceAfter=6),
    'h1': ParagraphStyle('h1', fontName='DVB', fontSize=13, leading=17, textColor=NAVY, spaceAfter=6),
    'sec': ParagraphStyle('s', fontName='DVB', fontSize=7, textColor=TEAL, spaceBefore=8, spaceAfter=3),
    'key': ParagraphStyle('key', fontName='DVB', fontSize=9.5, leading=14, textColor=NAVY),
    'p': ParagraphStyle('p', fontName='DV', fontSize=9, leading=14, textColor=BODY, spaceAfter=5),
    'term': ParagraphStyle('t', fontName='DV', fontSize=9, leading=14, textColor=BODY, leftIndent=10, spaceAfter=3),
    'q': ParagraphStyle('q', fontName='DVB', fontSize=9, leading=14, textColor=BODY, spaceBefore=3),
    'a': ParagraphStyle('a', fontName='DV', fontSize=9, leading=14, textColor=BODY, spaceAfter=4),
}
FOOT = 'Tiny object detection with continual learning — speaker notes'


def footer(c, doc):
    c.saveState()
    c.setFont('DV', 7); c.setFillColor(GREY)
    c.drawString(55, 32, FOOT)
    c.drawRightString(A4[0] - 55, 32, str(doc.page))
    c.restoreState()


def parse(notes):
    secs, cur = {}, None
    for line in notes.split('\n'):
        s = line.strip()
        if s in ('KEY MESSAGE', 'EXPLANATION', 'TERMS ON THIS SLIDE', 'IF YOU ARE ASKED'):
            cur = s; secs[cur] = []; continue
        if cur and s:
            secs[cur].append(s)
    return secs


def slide_title(s, i):
    t = [sh.text_frame.text for sh in s.shapes if sh.has_text_frame]
    title = t[1].replace('\n', ' ') if len(t) > 1 else ''
    return f'Slide {i} · Title: {title}' if i == 1 else f'Slide {i} · {title}'


def build(pptx, pngdir, out):
    prs = Presentation(pptx)
    n = len(prs.slides)
    pngs = sorted(glob.glob(os.path.join(pngdir, '*.png')), key=lambda p: int(re.findall(r'(\d+)\.png$', p)[0]))
    assert len(pngs) == n, (len(pngs), n)
    doc = BaseDocTemplate(out, pagesize=A4, leftMargin=55, rightMargin=55, topMargin=55, bottomMargin=60,
                          title='Speaker notes — Tiny object detection with continual learning', author='Ashutosh Shrivastava')
    fr = Frame(55, 60, A4[0] - 110, A4[1] - 115, id='f', leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id='p', frames=[fr], onPage=footer)])
    W = A4[0] - 110
    E = []
    E += [Spacer(1, 150), Paragraph('Speaker notes', ST['kicker']),
          Paragraph('Tiny object detection with<br/>continual learning', ST['h0']),
          Paragraph('B.Tech project, IIT Goa · Ashutosh Shrivastava · Supervisor: Dr. Shitala Prasad · December 2026', ST['meta']),
          Paragraph('How to use these notes', ST['h2']),
          Paragraph(f'Each of the {n} slides of the presentation has one section here: a picture of the slide, its key message, '
                    'a detailed explanation of everything on the slide, the terms it uses, and questions that may be asked about it. '
                    'Read the slide and its section together. The notes are written so that someone who has not seen the report or the '
                    'code can follow what was done in the project and why.', ST['p']),
          Paragraph('Every number in the notes is a measured result from the project runs, except where a value is explicitly called '
                    'an example. AP values are COCO mAP over IoU 0.50 to 0.95, in percent.', ST['p']),
          Paragraph('The same text is also stored as speaker notes inside the copy of the deck named “Tiny Object Detection with '
                    'Continual Learning — BTP speaker notes.pptx”.', ST['p'])]
    for i, (s, png) in enumerate(zip(prs.slides, pngs), 1):
        E.append(PageBreak())
        E.append(Paragraph(escape(slide_title(s, i)), ST['h1']))
        img = Image(png, width=W, height=W * 9 / 16)
        t = Table([[img]], colWidths=[W]); t.setStyle(TableStyle([('BOX', (0, 0), (-1, -1), 0.6, HexColor('#C9CCD1')),
                                                                ('LEFTPADDING', (0, 0), (-1, -1), 0), ('RIGHTPADDING', (0, 0), (-1, -1), 0),
                                                                ('TOPPADDING', (0, 0), (-1, -1), 0), ('BOTTOMPADDING', (0, 0), (-1, -1), 0)]))
        E += [t, Spacer(1, 6)]
        notes = s.notes_slide.notes_text_frame.text if s.has_notes_slide and s.notes_slide.notes_text_frame is not None else ''
        sec = parse(notes)
        if 'KEY MESSAGE' in sec:
            E.append(Paragraph('KEY MESSAGE', ST['sec']))
            k = Table([[Paragraph(escape(' '.join(sec['KEY MESSAGE'])), ST['key'])]], colWidths=[W])
            k.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), HexColor('#E6EFF0')), ('LEFTPADDING', (0, 0), (-1, -1), 7),
                                   ('RIGHTPADDING', (0, 0), (-1, -1), 7), ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 7)]))
            E.append(k)
        if 'EXPLANATION' in sec:
            E.append(Paragraph('EXPLANATION', ST['sec']))
            E += [Paragraph(escape(x), ST['p']) for x in sec['EXPLANATION']]
        if 'TERMS ON THIS SLIDE' in sec:
            E.append(Paragraph('TERMS ON THIS SLIDE', ST['sec']))
            for x in sec['TERMS ON THIS SLIDE']:
                x = x.lstrip('-').strip()
                if ':' in x:
                    a, b = x.split(':', 1); x = f'<b>{escape(a)}</b>:{escape(b)}'
                else:
                    x = escape(x)
                E.append(Paragraph(x, ST['term']))
        if 'IF YOU ARE ASKED' in sec:
            E.append(Paragraph('IF YOU ARE ASKED', ST['sec']))
            for x in sec['IF YOU ARE ASKED']:
                E.append(Paragraph(escape(x), ST['q'] if x.startswith('Q:') else ST['a']))
    doc.build(E)


if __name__ == '__main__':
    build(*sys.argv[1:4])
