import os.path as osp
import sys
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from report_flowcharts_figs import *  # noqa: F401,F403  (FIG_RUN, FIG_STEP, FIG_STAR, FIG_PSEUDO)
src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding='utf-8').read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
rep(r"\usetikzlibrary{positioning,arrows.meta}",
    r"\usetikzlibrary{positioning,arrows.meta,shapes.geometric}" "\n"
    r"\newcommand{\flowcomp}[1]{\textcolor{teal!65!black}{\textbf{#1}}}")
rep(r"Figure~\ref{fig:ours} shows one stage of FULL and where each component acts.",
    r"Figure~\ref{fig:ours} shows one stage of FULL and where each component acts. Figures~\ref{fig:flowrun} and~\ref{fig:flowstep} show the same method as flowcharts: a complete training run, and one training step of the student.")
rep("\\label{fig:ours}\n\\end{figure}\n", "\\label{fig:ours}\n\\end{figure}\n" + FIG_RUN + FIG_STEP)
rep(r"while the detector and the mechanisms that keep old knowledge differ.",
    r"while the detector and the mechanisms that keep old knowledge differ. Figure~\ref{fig:flowstar} details one STAR-IOD task as a flowchart, and Figure~\ref{fig:flowpseudo} compares, decision by decision, how the two methods make pseudo-labels.")
rep("\\label{fig:star}\n\\end{figure}\n", "\\label{fig:star}\n\\end{figure}\n" + FIG_STAR + FIG_PSEUDO)
rep(r"to YOLO-World scores of tiny objects (Figure~\ref{fig:star}).",
    r"to YOLO-World scores of tiny objects (Figures~\ref{fig:star} and~\ref{fig:flowpseudo}).")
open(dst, 'w', encoding='utf-8').write(s)
