"""Builds the updated deck and speaker-notes deck.
usage: python3 build_decks.py <deck.pptx> <notes.pptx> <outdir> [figdir]"""
import os
import sys
from pptx import Presentation
from slidekit import move_slide, renumber, set_text
from pipeline_slides import slide_our_pipeline, slide_star_vs_ours
import notes_text as N

deck_in, notes_in, outdir = sys.argv[1:4]
figdir = sys.argv[4] if len(sys.argv) > 4 else None


def title_of(s):
    t = [sh for sh in s.shapes if sh.has_text_frame]
    return t[1].text_frame.text if len(t) > 1 else ''


def find(prs, title):
    for i, s in enumerate(prs.slides):
        if title_of(s).startswith(title):
            return i
    raise KeyError(title)


def fix_whats_new(s):
    tbl = [sh for sh in s.shapes if sh.has_table][0].table
    for r in tbl.rows:
        c = [cell for cell in r.cells]
        if c[0].text == 'New mechanisms':
            set_cell(c[0], 'New mechanism'); set_cell(c[1], 'C3'); set_cell(c[2], 'old-model scores as targets for old classes on background')
        if c[0].text == 'Adapted from other work':
            set_cell(c[1], 'A2, C1, C2, C4')
            set_cell(c[2], 'repeat-factor sampling (LVIS), replay memory, per-class 2-means thresholds (idea of STAR-IOD’s CPG), weight interpolation')


def set_cell(cell, text):
    p0 = cell.text_frame.paragraphs[0]
    for p in cell.text_frame.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    p0.runs[0].text = text
    for r in p0.runs[1:]:
        r._r.getparent().remove(r._r)


def build(path, with_notes):
    prs = Presentation(path)
    tpl = prs.slides[find(prs, 'The baseline: YOLO-IOD')]
    fix_whats_new(prs.slides[find(prs, 'What is new compared with YOLO-IOD')])
    a = slide_our_pipeline(prs, tpl)
    move_slide(prs, a, find(prs, 'FULL: the combined method') + 1)
    b = slide_star_vs_ours(prs, tpl)
    move_slide(prs, b, find(prs, 'FULL exceeds the published state of the art'))
    import flow_slides as FL
    f1 = FL.slide_flow_run(prs, tpl); move_slide(prs, f1, find(prs, 'Our pipeline: how FULL runs one stage') + 1)
    f2 = FL.slide_flow_step(prs, tpl); move_slide(prs, f2, find(prs, 'Flowchart: one complete training run') + 1)
    f3 = FL.slide_flow_star(prs, tpl); move_slide(prs, f3, find(prs, 'STAR-IOD and our method: two pipelines'))
    f4 = FL.slide_flow_pseudo(prs, tpl); move_slide(prs, f4, find(prs, 'STAR-IOD and our method: two pipelines'))
    boxes = []
    if figdir:
        import box_slides as BX
        c = BX.slide_aitod(prs, tpl, figdir)
        move_slide(prs, c, find(prs, 'Where the AI-TOD gain comes from') + 1)
        d = BX.slide_dior(prs, tpl, figdir)
        move_slide(prs, d, find(prs, 'First-stage classes after three more stages') + 1)
        boxes = [(c, BX.NOTE_AITOD), (d, BX.NOTE_DIOR)]
    concl = prs.slides[find(prs, 'Conclusion')]
    hits = 0
    for sh in concl.shapes:
        if sh.has_text_frame:
            for para in sh.text_frame.paragraphs:
                for r in para.runs:
                    if 'Two new mechanisms (C2, C3),' in r.text:
                        r.text = r.text.replace('Two new mechanisms (C2, C3),', 'Per-class pseudo-label thresholds (C2, an idea also in STAR-IOD) and old-class score protection (C3),'); hits += 1
    assert hits == 1, hits
    from pptx.util import Inches as _In
    tx = [sh for sh in concl.shapes if sh.has_text_frame]
    meth = [sh for sh in tx if sh.text_frame.text.startswith('Method.')][0]
    res = [sh for sh in tx if sh.text_frame.text.startswith('Result.')][0]
    meth.height = meth.height + _In(0.32); res.top = res.top + _In(0.32)
    renumber(prs)
    if with_notes:
        donor = prs.slides[find(prs, 'Precision-first pseudo-labels')].notes_slide
        body = [sh for sh in donor.shapes if sh.has_text_frame and 'KEY MESSAGE' in sh.text_frame.text][0]
        for s, txt in [(a, N.NOTE_OUR_PIPELINE), (b, N.NOTE_STAR_VS_OURS), (f1, N.NOTE_FLOW_RUN), (f2, N.NOTE_FLOW_STEP), (f3, N.NOTE_FLOW_STAR), (f4, N.NOTE_FLOW_PSEUDO)] + boxes:
            ns = s.notes_slide
            tf = ns.notes_text_frame
            if tf is None:
                import copy as _c
                ns.shapes._spTree.append(_c.deepcopy(body._element))
                tf = [sh for sh in ns.shapes if sh.has_text_frame][-1].text_frame
            tf.text = txt
        s15 = prs.slides[find(prs, 'Precision-first pseudo-labels')]
        tf = s15.notes_slide.notes_text_frame
        assert N.C2_QA_OLD in tf.text, 'C2 Q&A not found'
        tf.text = tf.text.replace(N.C2_QA_OLD, N.C2_QA_NEW)
        s20 = prs.slides[find(prs, 'What is new compared with YOLO-IOD')]
        tf = s20.notes_slide.notes_text_frame
        t = tf.text
        for o, n in N.WHATSNEW_REPL:
            assert o in t, o
            t = t.replace(o, n)
        tf.text = t
        tf = concl.notes_slide.notes_text_frame
        o_ = 'Method: two new mechanisms (C2, C3),'
        assert o_ in tf.text
        tf.text = tf.text.replace(o_, "Method: per-class pseudo-label thresholds (C2, the idea of STAR-IOD's CPG with a different rule) and old-class score protection (C3),")
    return prs


os.makedirs(outdir, exist_ok=True)
build(deck_in, False).save(os.path.join(outdir, 'deck.pptx'))
build(notes_in, True).save(os.path.join(outdir, 'notes.pptx'))
p = Presentation(os.path.join(outdir, 'notes.pptx'))
for i, s in enumerate(p.slides, 1):
    print(i, title_of(s)[:60], '| notes', len(s.notes_slide.notes_text_frame.text) if s.has_notes_slide else 0)
