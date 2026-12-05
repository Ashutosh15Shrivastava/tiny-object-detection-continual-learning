"""Helpers to add slides to the BTP deck in its own style (python-pptx)."""
import copy
import re
from lxml import etree
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

BG, CARD, BORDER = 'F6F4EF', 'FBFAF6', 'CFC8B8'
TEAL, NAVY, BODY, RUST, LTEAL, BEIGE = '1F5F6B', '1B2430', '4A5363', 'A44E1C', 'DCE9EA', 'ECE7DC'
GREY = '8A8F98'
SANS, SERIF = 'Public Sans', 'EB Garamond'


def rgb(h):
    return RGBColor.from_string(h)


def new_slide(prs, template, label, title, subtitle=None):
    """Slide with the template's layout, background, label/title/subtitle/footer."""
    s = prs.slides.add_slide(template.slide_layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    tb = template._element.cSld.bg
    if tb is not None:
        s._element.cSld.insert(0, copy.deepcopy(tb))
    shapes = list(template.shapes)
    keep = [shapes[0], shapes[1]] + ([shapes[2]] if subtitle else [])
    keep += [sh for sh in shapes if sh.has_text_frame and sh.top > Inches(6.7)]   # footer + page number
    for sh in keep:
        s.shapes._spTree.append(copy.deepcopy(sh._element))
    new = list(s.shapes)
    set_text(new[0], label)
    set_text(new[1], title)
    if subtitle:
        set_text(new[2], subtitle)
    return s


def set_text(shape, text):
    """Replace a text frame's text, keeping the first run's formatting."""
    tf = shape.text_frame
    p0 = tf.paragraphs[0]
    for p in tf.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    runs = p0.runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def rect(slide, x, y, w, h, fill=CARD, line=BORDER, lw=1.0, shape=MSO_SHAPE.RECTANGLE):
    sp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        sp.fill.solid(); sp.fill.fore_color.rgb = rgb(fill)
    else:
        sp.fill.background()
    if line:
        sp.line.color.rgb = rgb(line); sp.line.width = Pt(lw)
    else:
        sp.line.fill.background()
    sp.shadow.inherit = False
    if sp.has_text_frame:
        sp.text_frame.text = ''
    return sp


def text(slide, x, y, w, h, paras, size=12, color=BODY, bold=False, font=SANS, align='l',
         anchor='t', spacing=None):
    """paras: str | list of str | list of list of (text, {bold, color, size, font, italic})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {'t': MSO_ANCHOR.TOP, 'm': MSO_ANCHOR.MIDDLE, 'b': MSO_ANCHOR.BOTTOM}[anchor]
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {'l': PP_ALIGN.LEFT, 'c': PP_ALIGN.CENTER, 'r': PP_ALIGN.RIGHT}[align]
        if spacing:
            p.line_spacing = spacing
        segs = [(para, {})] if isinstance(para, str) else para
        for t, st in segs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = st.get('font', font)
            f.size = Pt(st.get('size', size))
            f.bold = st.get('bold', bold)
            f.italic = st.get('italic', False)
            f.color.rgb = rgb(st.get('color', color))
            rPr = r._r.get_or_add_rPr()
            for tag in ('a:ea', 'a:cs'):
                el = rPr.find(qn(tag))
                if el is None:
                    el = etree.SubElement(rPr, qn(tag))
                el.set('typeface', st.get('font', font))
    return tb


def chip(slide, x, y, label, color=TEAL, w=None, size=10.5):
    w = w or (0.16 + 0.085 * len(label))
    sp = rect(slide, x, y, w, 0.24, fill='FFFFFF', line=color, lw=1.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    sp.adjustments[0] = 0.5
    tf = sp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.name = SANS; r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = rgb(color)
    return w


def arrow(slide, x1, y1, x2, y2, color='8A8F98', w=1.5):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color); c.line.width = Pt(w)
    ln = c.line._get_or_add_ln()
    te = etree.SubElement(ln, qn('a:tailEnd')); te.set('type', 'triangle'); te.set('w', 'med'); te.set('len', 'med')
    return c


def accent(slide, x, y, w, color=TEAL, h=0.045):
    return rect(slide, x, y, w, h, fill=color, line=None)


def move_slide(prs, slide, new_index):
    lst = prs.slides._sldIdLst
    ids = list(lst)
    el = [i for i in ids if prs.slides.part.related_part(i.rId) is slide.part][0] if False else None
    for sid in ids:
        if sid.get(qn('r:id')) and prs.part.related_part(sid.get(qn('r:id'))) is slide.part:
            el = sid
    lst.remove(el)
    lst.insert(new_index, el)


def renumber(prs):
    for i, s in enumerate(prs.slides, 1):
        for sh in s.shapes:
            if sh.has_text_frame and sh.left > Inches(12.0) and sh.top > Inches(6.7) and re.fullmatch(r'\d+', sh.text_frame.text.strip()):
                set_text(sh, str(i))
