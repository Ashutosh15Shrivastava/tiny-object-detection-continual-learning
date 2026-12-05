from slidekit import *


def slide_our_pipeline(prs, template):
    s = new_slide(prs, template, '4 · OUR METHODS', 'Our pipeline: how FULL runs one stage',
                  'Stage 0 builds the base model, then every stage runs five steps. Teal: ours · grey: YOLO-IOD')
    # stage 0 strip
    rect(s, 0.89, 2.36, 11.55, 0.78)
    accent(s, 0.89, 2.36, 11.55)
    text(s, 1.07, 2.5, 2.3, 0.25, 'STAGE 0 · BASE MODEL M₀', size=11, color=TEAL, bold=True)
    text(s, 1.07, 2.77, 2.3, 0.3, 'first classes, all labels', size=11, color=BODY)
    text(s, 3.45, 2.52, 6.4, 0.5, [[('Trained like joint training: ', {'bold': True, 'color': NAVY}),
                                    ('all parameters change (no kernel selection); CPR marks unknown objects so later classes are not taught as background.', {})]],
         size=12, color=BODY)
    cx = 10.0
    for lab, col in (('D2', TEAL), ('A1', TEAL), ('A2', TEAL), ('A6', TEAL), ('CPR', GREY)):
        cx += chip(s, cx, 2.63, lab, col) + 0.07
    # stage t flow
    W, G, Y, H = 2.05, 0.325, 3.36, 2.32
    cards = [
        ('1 · DATA', 'Stage-t images', 'Every image with a new class; labels for the new classes only.', [('A2', TEAL), ('A6', TEAL)]),
        ('2 · PSEUDO-LABELS', 'Old model M(t−1)', 'Labels old classes on these images. Per-class threshold τ_c from 2-means of its scores; one class per object.', [('CPR', GREY), ('C2', TEAL)]),
        ('3 · STAGE TEACHER', 'Mˢ(t)', 'Learns the new classes alone; all of its parameters train.', [('D1', TEAL), ('A1', TEAL)]),
        ('4 · STUDENT', 'M(t) from M(t−1)', 'Only 12 % of kernels change; learns labels + pseudo-labels and copies both teachers.', [('IKS', GREY), ('CAKD', GREY), ('C3', TEAL), ('E0', TEAL), ('E1', TEAL)]),
        ('5 · TEST, HAND OVER', 'All classes so far', 'M(t) is evaluated, then becomes the old model of stage t+1.', []),
    ]
    for i, (k, t, b, chips) in enumerate(cards):
        x = 0.89 + i * (W + G)
        rect(s, x, Y, W, H)
        accent(s, x, Y, W, TEAL if any(c == TEAL for _, c in chips) else GREY)
        text(s, x + 0.14, Y + 0.16, W - 0.28, 0.22, k, size=10, color=TEAL, bold=True)
        text(s, x + 0.14, Y + 0.42, W - 0.28, 0.3, t, size=13, color=NAVY, bold=True)
        text(s, x + 0.14, Y + 0.78, W - 0.28, 1.0, b, size=11, color=BODY)
        rows_, cur, used = [], [], 0.0
        for lab, col in chips:
            w = 0.16 + 0.085 * len(lab) + 0.06
            if cur and used + w > W - 0.24:
                rows_.append(cur); cur, used = [], 0.0
            cur.append((lab, col)); used += w
        if cur: rows_.append(cur)
        for r_i, row in enumerate(rows_):
            cx, cy = x + 0.14, Y + H - 0.38 - (len(rows_) - 1 - r_i) * 0.3
            for lab, col in row:
                cx += chip(s, cx, cy, lab, col) + 0.06
        if i < 4:
            arrow(s, x + W + 0.04, Y + H / 2, x + W + G - 0.04, Y + H / 2)
    # loss strip
    rect(s, 0.89, 5.86, 11.55, 0.72, fill='FFFFFF')
    text(s, 1.07, 5.95, 11.2, 0.55, [
        [('Student loss  ', {'bold': True, 'color': TEAL, 'size': 11}),
         ('L = L_det(labels, pseudo-labels, C3 targets) + (G/2)·[1000·KD_cls,old + 2·KD_box,old + 800·KD_cls,new + KD_box,new]', {'color': NAVY, 'size': 11.5})],
        [('G = number of GPUs (E0). Teachers frozen, their BatchNorm fixed (E1). Exemplar-free: no image of an earlier stage is stored.', {'size': 11})]],
        size=12, color=BODY)
    return s


def slide_star_vs_ours(prs, template):
    s = new_slide(prs, template, '5 · RESULTS · COMPARISON WITH PUBLISHED WORK (DIOR-IOD)', 'STAR-IOD and our method: two pipelines',
                  'Same benchmark rules, different detector and different ways of keeping the old classes.')
    cols = ['DETECTOR', 'PSEUDO-LABELS', 'DISTILLATION', 'WHICH WEIGHTS TRAIN', 'SCHEDULE']
    X0, HW, CW, GAP = 0.89, 1.55, 1.93, 0.07
    Y0 = 2.3
    for j, c in enumerate(cols):
        text(s, X0 + HW + GAP + j * (CW + GAP) + 0.12, Y0, CW - 0.2, 0.22, c, size=10, color=TEAL, bold=True)
    rows = [
        ('STAR-IOD', 'arXiv 2026 · published SOTA', RUST, [
            'Grounding DINO: transformer decoder with object queries (DETR-style).',
            'CPG, per class: bank of scores > 0.3; 1-D 2-means; τ_c = lowest score of the high cluster. Drop if IoU ≥ 0.7 to a real box.',
            'One frozen teacher (old model). STD: class prototypes per object size + background, match their distance structure (KL, ×3). CRD: logit + box KD.',
            'No parameter selection described.',
            '25 epochs per task; AdamW 1e-4; batch 4; one GPU.']),
        ('OURS · FULL', 'YOLO-IOD + our components', TEAL, [
            'YOLO-World-X: one-stage, real-time; 13,125 prior points at 800 px; classes as CLIP text.',
            'CPR + C2, per class: scores ≥ 0.05; 1-D 2-means; τ_c = midpoint of the cluster means, in [0.1, 0.5]. Drop if IoU ≥ 0.5; one class per object.',
            'Two frozen teachers (old model + stage teacher). CAKD: embedding + GIoU KD, weighted by teacher confidence; E0, E1. C3: old scores kept on background.',
            'Student: top 12 % of kernels (IKS). Base model and stage teacher: all (D1, D2).',
            '20 epochs per stage; A1 warm-up, A2 rare-class sampling, A6 flips; 2 GPUs (1 for 5+5+5+5).']),
    ]
    RH = 1.63
    for i, (name, sub, col, cells) in enumerate(rows):
        y = Y0 + 0.34 + i * (RH + 0.12)
        rect(s, X0, y, HW, RH, fill=col if False else CARD)
        accent(s, X0, y, HW, col)
        text(s, X0 + 0.12, y + 0.18, HW - 0.2, 0.3, name, size=13, color=col, bold=True)
        text(s, X0 + 0.12, y + 0.5, HW - 0.2, 0.6, sub, size=10.5, color=BODY)
        for j, c in enumerate(cells):
            x = X0 + HW + GAP + j * (CW + GAP)
            rect(s, x, y, CW, RH)
            accent(s, x, y, CW, col)
            text(s, x + 0.12, y + 0.15, CW - 0.22, RH - 0.25, c, size=10.5, color=BODY)
    y = Y0 + 0.32 + 2 * (RH + 0.12)
    rect(s, X0, y, 11.55, 0.6, fill='FFFFFF')
    text(s, X0 + 0.18, y + 0.09, 11.2, 0.45, [
        [('Shared idea  ', {'bold': True, 'color': TEAL}),
         ('Both set a pseudo-label threshold per class by splitting the old model’s scores into two groups (1-D 2-means), first published in STAR-IOD’s CPG. ', {}),
         ('The threshold rule, its range and the overlap test differ.', {})]], size=11.5, color=BODY)
    return s
