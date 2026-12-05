"""Box-figure slides (ground truth | YOLO-IOD | FULL) from figures/selection.json."""
import json
import os
from pptx.util import Inches
from slidekit import *

_sel = None
NOTE_AITOD = NOTE_DIOR = ''


def sel(figdir):
    global _sel
    if _sel is None:
        _sel = json.load(open(os.path.join(figdir, 'selection.json')))
    return _sel


def _slide(prs, tpl, figdir, ds, label, title, subtitle):
    S = sel(figdir)[ds]
    s = new_slide(prs, tpl, label, title, subtitle)
    P, G, X0, Y = 3.72, 0.195, 0.89, 2.62
    heads = [('GROUND TRUTH', f"{S['gt_n']} labelled objects", TEAL, 'gt'),
             ('YOLO-IOD AS RELEASED', 'our run', GREY, 'yoloiod'),
             ('FULL (OURS)', 'exemplar-free', TEAL, 'full')]
    for j, (h, sub, col, key) in enumerate(heads):
        x = X0 + j * (P + G)
        text(s, x, 2.3, P, 0.25, [[(h, {'bold': True, 'color': col, 'size': 11}), ('   ' + sub, {'size': 11})]], size=11)
        s.shapes.add_picture(os.path.join(figdir, S['panels'][key]), Inches(x), Inches(Y), Inches(P), Inches(P))
        rect(s, x, Y, P, P, fill=None, line=BORDER, lw=0.75)
        if key != 'gt':
            st = S['stats'][key]
            text(s, x, Y + P + 0.08, P, 0.3, [[(f"{st['ok']} correct", {'bold': True, 'color': '1E8A4C'}), (' · ', {}),
                                               (f"{st['wrong']} wrong", {'bold': True, 'color': 'C0392B'}), (' · ', {}),
                                               (f"{st['missed']} missed", {'bold': True, 'color': 'B7791F'})]], size=11.5)
        else:
            text(s, x, Y + P + 0.08, P, 0.3, S['gt_caption'], size=11)
    return s


def slide_aitod(prs, tpl, figdir):
    global NOTE_AITOD
    S = sel(figdir)['aitod']
    NOTE_AITOD = S['note']
    return _slide(prs, tpl, figdir, 'aitod', '5 · RESULTS · TINY OBJECTS, AN EXAMPLE',
                  'One AI-TOD image: ground truth and both models', S['subtitle'])


def slide_dior(prs, tpl, figdir):
    global NOTE_DIOR
    S = sel(figdir)['dior']
    NOTE_DIOR = S['note']
    return _slide(prs, tpl, figdir, 'dior', '5 · RESULTS · FORGETTING, AN EXAMPLE',
                  'One DIOR-IOD image after four stages', S['subtitle'])
