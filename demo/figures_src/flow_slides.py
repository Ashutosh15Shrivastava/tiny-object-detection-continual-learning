"""Flowchart slides (process boxes, decision diamonds, terminals, routed arrows)."""
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from lxml import etree
from pptx.oxml.ns import qn
from slidekit import *

OURS_FILL, STAR_FILL, NEUTRAL = 'EEF5F5', 'F8EFE8', CARD


def node(s, x, y, w, h, title, body=None, comps=None, kind='proc', fill=CARD, line=BORDER, size=10.5, tcol=NAVY):
    shp = {'proc': MSO_SHAPE.ROUNDED_RECTANGLE, 'dec': MSO_SHAPE.DIAMOND, 'term': MSO_SHAPE.ROUNDED_RECTANGLE}[kind]
    sp = rect(s, x, y, w, h, fill=fill, line=line, lw=1.25 if kind != 'proc' else 1.0, shape=shp)
    if kind == 'term':
        sp.adjustments[0] = 0.5
    elif kind == 'proc':
        sp.adjustments[0] = 0.12
    tf = sp.text_frame
    tf.word_wrap = True
    m = 0.06 if kind == 'dec' else 0.09
    tf.margin_left = tf.margin_right = Inches(m); tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    paras = [[(title, {'bold': True, 'color': tcol})]]
    if body:
        paras.append([(body, {})])
    if comps:
        paras.append([(comps, {'bold': True, 'color': TEAL, 'size': size - 0.5})])
    for i, segs in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        for t, st in segs:
            r = p.add_run(); r.text = t
            f = r.font; f.name = SANS; f.size = Pt(st.get('size', size)); f.bold = st.get('bold', False)
            f.color.rgb = rgb(st.get('color', BODY))
    return sp


def path(s, pts, color='6B7280', w=1.5, label=None, lpos=None, lsize=9.5, arrow=True, lw=3.6):
    """Polyline of straight segments; arrowhead on the last one."""
    for i in range(len(pts) - 1):
        (x1, y1), (x2, y2) = pts[i], pts[i + 1]
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.color.rgb = rgb(color); c.line.width = Pt(w)
        if arrow and i == len(pts) - 2:
            ln = c.line._get_or_add_ln()
            te = etree.SubElement(ln, qn('a:tailEnd')); te.set('type', 'triangle'); te.set('w', 'med'); te.set('len', 'med')
    if label:
        lx, ly = lpos
        text(s, lx, ly, lw, 0.22, [[(label, {'bold': True, 'color': color})]], size=lsize)


def legend(s, y, items):
    x = 0.89
    for lab, fill, line in items:
        rect(s, x, y + 0.03, 0.22, 0.16, fill=fill, line=line, lw=1.0)
        text(s, x + 0.28, y, 2.6, 0.22, lab, size=10)
        x += 0.45 + 0.085 * len(lab)


# ------------------------------------------------------------------ 1. whole run
def slide_flow_run(prs, tpl):
    s = new_slide(prs, tpl, '4 · OUR METHODS · FLOWCHART', 'Flowchart: one complete training run',
                  'What the pipeline executes, step by step; each step is resumable and logged.')
    H1, Y1 = 0.88, 2.42
    # lane labels
    text(s, 0.89, Y1 - 0.02, 1.2, 0.5, [[('STAGE 0', {'bold': True, 'color': TEAL})], [('once', {})]], size=10)
    text(s, 0.89, 3.98, 1.2, 0.5, [[('STAGE t', {'bold': True, 'color': TEAL})], [('t = 1 … T', {})]], size=10)
    xs = [2.0, 3.65, 5.95, 8.45]
    node(s, xs[0], Y1 + 0.17, 1.35, 0.55, 'Start', 'classes split into stages', kind='term', fill='FFFFFF', line=TEAL, size=10)
    node(s, xs[1], Y1, 2.0, H1, 'CPR: unknown objects', 'pre-trained YOLO-World labels "unknown" objects', fill=NEUTRAL)
    node(s, xs[2], Y1, 2.2, H1, 'Train base model M₀', 'first classes + unknowns; all parameters', 'D2 · A1 · A2 · A6', fill=OURS_FILL, line=TEAL)
    node(s, xs[3], Y1, 1.75, H1, 'Evaluate M₀', 'on the stage-0 classes', fill=NEUTRAL)
    for a, b, wa in ((0, 1, 1.35), (1, 2, 2.0), (2, 3, 2.2)):
        path(s, [(xs[a] + wa + 0.02, Y1 + H1 / 2), (xs[b] - 0.02, Y1 + H1 / 2)])
    # stage t lane
    Y2, H2 = 3.9, 1.05
    W = [1.62, 1.62, 1.62, 1.95, 1.5]
    X = [2.0]
    for w in W[:-1]:
        X.append(X[-1] + w + 0.27)
    titles = [('Pseudo-labels', 'M(t−1) labels old classes on stage-t images', 'C2', OURS_FILL, TEAL),
              ('Train stage teacher Mˢ(t)', 'new classes only; all parameters', 'D1 · A1 · A2 · A6', OURS_FILL, TEAL),
              ('Merge weights', 'student = M(t−1); frozen copies of M(t−1) and Mˢ(t)', None, NEUTRAL, BORDER),
              ('Train student M(t)', 'IKS importance pass, then 20 epochs with CAKD', 'C3 · E0 · E1 · A1 · A2 · A6', OURS_FILL, TEAL),
              ('Evaluate M(t)', 'on all classes seen so far', None, NEUTRAL, BORDER)]
    for i, (t, b, c, f, l) in enumerate(titles):
        node(s, X[i], Y2, W[i], H2, t, b, c, fill=f, line=l, size=10)
        if i < 4:
            path(s, [(X[i] + W[i] + 0.02, Y2 + H2 / 2), (X[i + 1] - 0.02, Y2 + H2 / 2)])
    # stage 0 -> stage 1
    ex = xs[3] + 1.75 / 2
    path(s, [(ex, Y1 + H1 + 0.02), (ex, Y1 + H1 + 0.2), (X[0] + W[0] / 2, Y1 + H1 + 0.2), (X[0] + W[0] / 2, Y2 - 0.02)],
         label='t = 1', lpos=(X[0] + W[0] / 2 + 0.08, Y1 + H1 + 0.22))
    # decision
    dx, dw, dh = X[4] + W[4] + 0.27, 1.2, 1.05
    node(s, dx, Y2, dw, dh, 'Last stage?', kind='dec', fill='FFFFFF', line=NAVY, size=10)
    path(s, [(X[4] + W[4] + 0.02, Y2 + H2 / 2), (dx - 0.02, Y2 + H2 / 2)])
    # yes -> end (above the diamond)
    node(s, dx, Y1 + 0.17, dw, 0.55, 'End', 'final model M(T)', kind='term', fill='FFFFFF', line=TEAL, size=10)
    path(s, [(dx + dw / 2, Y2 - 0.02), (dx + dw / 2, Y1 + 0.17 + 0.55 + 0.02)], label='yes', lpos=(dx + dw / 2 + 0.08, Y1 + 1.0))
    # no -> loop back under the lane
    yl = Y2 + H2 + 0.3
    path(s, [(dx + dw / 2, Y2 + dh + 0.02), (dx + dw / 2, yl), (X[0] + W[0] / 2, yl), (X[0] + W[0] / 2, Y2 + H2 + 0.02)],
         label='no: t ← t + 1, M(t) becomes the old model', lpos=(X[1] + 0.3, yl + 0.03))
    legend(s, 5.92, [('our component acts here', OURS_FILL, TEAL), ('kept from YOLO-IOD', NEUTRAL, BORDER)])
    return s


# ------------------------------------------------------------------ 2. one student step
def slide_flow_step(prs, tpl):
    s = new_slide(prs, tpl, '4 · OUR METHODS · FLOWCHART', 'Flowchart: one training step of the student',
                  'How a batch becomes a loss and an update. Teachers are frozen; only the student learns.')
    R = [2.38, 3.6, 4.82]
    H = 0.95
    # inputs
    node(s, 0.89, R[1], 1.55, H, 'Batch', 'stage-t images, labels + pseudo-labels', fill='FFFFFF', line=NAVY, size=10)
    node(s, 2.72, R[0], 1.75, H, 'Student backbone + neck', 'image features', fill=OURS_FILL, line=TEAL, size=10)
    path(s, [(2.46, R[1] + H / 2), (2.6, R[1] + H / 2), (2.6, R[0] + H / 2), (2.7, R[0] + H / 2)])
    # three heads
    heads = [('Student head', 'predictions for all classes', None, OURS_FILL, TEAL),
             ('Old model’s head', 'frozen M(t−1), fed the student’s features', 'E1', OURS_FILL, TEAL),
             ('Stage teacher’s head', 'frozen Mˢ(t), fed the student’s features', 'E1', OURS_FILL, TEAL)]
    hx, hw = 4.82, 1.85
    for i, (t, b, c, f, l) in enumerate(heads):
        node(s, hx, R[i], hw, H, t, b, c, fill=f, line=l, size=10)
    path(s, [(4.49, R[0] + H / 2), (hx - 0.02, R[0] + H / 2)])
    path(s, [(4.65, R[0] + H / 2), (4.65, R[1] + H / 2), (hx - 0.02, R[1] + H / 2)])
    path(s, [(4.65, R[1] + H / 2), (4.65, R[2] + H / 2), (hx - 0.02, R[2] + H / 2)])
    text(s, 3.0, R[1] + 0.25, 1.6, 0.6, 'features scaled to each teacher’s statistics', size=9.5, color=GREY)
    # losses
    lx, lw = 7.0, 2.15
    losses = [('L_det', 'targets: labels, pseudo-labels; C3: old scores on background', 'C3'),
              ('KD old  ×1000 cls, ×2 box', 'vs the old model’s own output; weight = its top score', None),
              ('KD new  ×800 cls, ×1 box', 'vs the stage teacher’s own output', None)]
    for i, (t, b, c) in enumerate(losses):
        node(s, lx, R[i], lw, H, t, b, c, fill=OURS_FILL if c else NEUTRAL, line=TEAL if c else BORDER, size=9.5)
        path(s, [(hx + hw + 0.02, R[i] + H / 2), (lx - 0.02, R[i] + H / 2)])
    # sum and update
    sx, sw = 9.5, 1.32
    node(s, sx, R[1], sw, H, 'Total loss', 'L_det + (G/2)·KD', 'E0', fill=OURS_FILL, line=TEAL, size=10)
    for i in range(3):
        path(s, [(lx + lw + 0.02, R[i] + H / 2), (sx - 0.12, R[i] + H / 2), (sx - 0.12, R[1] + H / 2), (sx - 0.02, R[1] + H / 2)] if i != 1
             else [(lx + lw + 0.02, R[1] + H / 2), (sx - 0.02, R[1] + H / 2)])
    ux, uw = 11.05, 1.39
    node(s, ux, R[1], uw, H, 'Update (IKS)', 'only the selected 12 % of kernels change', fill=NEUTRAL, size=9.5)
    path(s, [(sx + sw + 0.02, R[1] + H / 2), (ux - 0.02, R[1] + H / 2)])
    path(s, [(ux + uw / 2, R[1] + H + 0.02), (ux + uw / 2, 5.98), (0.89 + 1.55 / 2, 5.98), (0.89 + 1.55 / 2, R[1] + H + 0.02)],
         label='next batch', lpos=(1.75, 5.74))
    text(s, 7.0, 5.74, 4.0, 0.22, 'E1: teachers’ BatchNorm keeps stored statistics', size=9.5, color=TEAL, bold=True)
    legend(s, 6.2, [('our component acts here', OURS_FILL, TEAL), ('kept from YOLO-IOD', NEUTRAL, BORDER)])
    return s


# ------------------------------------------------------------------ 3. STAR-IOD task
def slide_flow_star(prs, tpl):
    s = new_slide(prs, tpl, '5 · RESULTS · COMPARISON WITH PUBLISHED WORK (DIOR-IOD)', 'Flowchart: one task of STAR-IOD',
                  'As described in the STAR-IOD paper (Grounding DINO). One frozen teacher: the previous model.')
    C = dict(fill=STAR_FILL, line=RUST)
    c0, c1, c2, c3, c4 = 0.89, 2.75, 5.0, 7.85, 10.2
    w0, w1, w2, w3, w4 = 1.55, 1.95, 2.55, 2.05, 2.24
    r0, r1, r2, H = 2.38, 3.62, 4.95, 0.95
    node(s, c0, r0, w0, H, 'Task-t images', 'labels for the new classes', fill='FFFFFF', line=NAVY, size=10)
    node(s, c1, r0, w1, H, 'Teacher', 'previous model, frozen', fill=NEUTRAL, size=10)
    node(s, c2, r0, w2, H, 'CPG pseudo-labels', 'per class: scores > 0.3 → 1-D 2-means → τ_c = lowest score of the high cluster; drop if IoU ≥ 0.7 to a real box', **C, size=9.5)
    node(s, c3, r0, w3, H, 'Training targets', 'new labels + pseudo-labels', fill=NEUTRAL, size=10)
    for xa, wa, xb in ((c0, w0, c1), (c1, w1, c2), (c2, w2, c3)):
        path(s, [(xa + wa + 0.02, r0 + H / 2), (xb - 0.02, r0 + H / 2)])
    node(s, c1, r1, w1, H, 'Student', 'Grounding DINO; no parameter selection described', fill=NEUTRAL, size=10)
    path(s, [(c0 + w0 / 2, r0 + H + 0.02), (c0 + w0 / 2, r1 + H / 2), (c1 - 0.02, r1 + H / 2)])
    node(s, c3, r1, w3, H, 'L_detr', 'detection loss of the student on the targets', fill=NEUTRAL, size=10)
    path(s, [(c3 + w3 / 2, r0 + H + 0.02), (c3 + w3 / 2, r1 - 0.02)])
    path(s, [(c1 + w1 + 0.02, r1 + H / 2), (c3 - 0.02, r1 + H / 2)], label='predictions', lpos=(c2 + 0.75, r1 + H / 2 - 0.25), lw=1.4)
    # distillation inputs: teacher and student outputs -> STD and CRD
    yj = r2 - 0.2
    xs_t = c1 + w1 + 0.14
    path(s, [(c1 + w1 / 2, r1 + H + 0.02), (c1 + w1 / 2, yj)], arrow=False)
    path(s, [(c1 + w1 + 0.02, r0 + H * 0.75), (xs_t, r0 + H * 0.75), (xs_t, yj)], arrow=False, color='A0A4AB')
    path(s, [(c1 + w1 / 2, yj), (c3 + w3 / 2, yj)], arrow=False)
    path(s, [(c2 + w2 / 2, yj), (c2 + w2 / 2, r2 - 0.02)])
    path(s, [(c3 + w3 / 2, yj), (c3 + w3 / 2, r2 - 0.02)])
    text(s, c1 + 0.05, yj + 0.03, 2.2, 0.22, 'teacher and student outputs', size=9, color=GREY)
    node(s, c2, r2, w2, H, 'STD (feature topology)', 'query features by box size (S, M, L) → class prototypes + background → distances → KL(teacher ‖ student)', **C, size=9.5)
    node(s, c3, r2, w3, H, 'CRD (responses)', 'old-class logits (KL) and boxes, weighted by teacher confidence', **C, size=9.5)
    node(s, c4, (r1 + r2) / 2, w4, H, 'Total loss', 'L_detr + 3·L_STD + L_CRD', fill='FFFFFF', line=NAVY, size=10.5)
    tx, ty = c4, (r1 + r2) / 2
    path(s, [(c3 + w3 + 0.02, r1 + H / 2), (c3 + w3 + 0.16, r1 + H / 2), (c3 + w3 + 0.16, ty + H * 0.3), (tx - 0.02, ty + H * 0.3)])
    path(s, [(c3 + w3 + 0.02, r2 + H / 2), (c3 + w3 + 0.16, r2 + H / 2), (c3 + w3 + 0.16, ty + H * 0.7), (tx - 0.02, ty + H * 0.7)])
    path(s, [(c2 + w2 / 2, r2 + H + 0.02), (c2 + w2 / 2, 6.08), (tx + w4 / 2, 6.08), (tx + w4 / 2, ty + H + 0.02)])
    legend(s, 6.28, [('STAR-IOD component', STAR_FILL, RUST), ('standard step', NEUTRAL, BORDER)])
    return s


# ------------------------------------------------------------------ 4. pseudo-label decisions
def slide_flow_pseudo(prs, tpl):
    s = new_slide(prs, tpl, '5 · RESULTS · COMPARISON WITH PUBLISHED WORK (DIOR-IOD)', 'Flowchart: how each method makes pseudo-labels',
                  'Same idea, a per-class threshold from 2-means of the old model’s scores; different rules.')
    cols = [(0.89, 'STAR-IOD · CPG', RUST, STAR_FILL, [
                ('dec', 'score > 0.3?'),
                ('proc', 'add to the class’s score bank', '(up to 20,000 scores)'),
                ('proc', '1-D 2-means on the bank', 'τ_c = lowest score of the high cluster'),
                ('dec', 'score ≥ τ_c?'),
                ('dec', 'IoU with a real box ≥ 0.7?', None, 'yes'),
                ('proc', 'pseudo-label', None)]),
            (6.95, 'OURS · CPR + C2', TEAL, OURS_FILL, [
                ('dec', 'score ≥ 0.05 and IoU < 0.5 to real boxes?'),
                ('proc', 'collect per class', '(fewer than 10: τ_c = 0.1)'),
                ('proc', '1-D 2-means', 'τ_c = clip((μ_low + μ_high) / 2, 0.1, 0.5)'),
                ('dec', 'score > τ_c?'),
                ('proc', 'one class per object', 'class-agnostic NMS, IoU > 0.65'),
                ('proc', 'pseudo-label', 'its score becomes a soft target')])]
    for x0, name, col, fill, steps in cols:
        W = 3.3
        text(s, x0, 2.28, 5.4, 0.25, [[(name, {'bold': True, 'color': col})], ], size=12)
        node(s, x0 + 0.65, 2.56, 2.0, 0.32, 'old model’s predictions', kind='term', fill='FFFFFF', line=NAVY, size=9.5)
        y = 3.03
        prev_bottom = 2.88
        for st in steps:
            kind = st[0]
            h = 0.48 if kind == 'dec' else 0.43
            w = W if kind == 'dec' else 3.0
            x = x0 + (W - w) / 2
            last = st[1] == 'pseudo-label'
            node(s, x, y, w, h, st[1], st[2] if len(st) > 2 else None, kind=kind,
                 fill=('FFFFFF' if kind == 'dec' else (fill if not last else 'FFFFFF')), line=(NAVY if kind == 'dec' else col),
                 size=9.5)
            path(s, [(x0 + W / 2, prev_bottom + 0.01), (x0 + W / 2, y - 0.01)])
            if kind == 'dec':
                bad = st[3] if len(st) > 3 else 'no'
                ok_ = 'no' if bad == 'yes' else 'yes'
                path(s, [(x0 + W + 0.01, y + h / 2), (x0 + W + 0.45, y + h / 2)], color='B0473B')
                text(s, x0 + W + 0.5, y + h / 2 - 0.11, 1.2, 0.22, [[(bad + ': ', {'bold': True, 'color': 'B0473B'}), ('discard', {'color': 'B0473B'})]], size=9.5)
                text(s, x0 + W / 2 + 0.07, y + h + 0.005, 0.5, 0.15, ok_, size=8.5, color=GREY, bold=True)
            prev_bottom = y + h
            y += h + 0.15
    return s
