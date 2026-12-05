import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding='utf-8').read()
def block(label):
    end = s.index('\\label{%s}' % label)
    start = s.rindex('\\begin{figure}', 0, end)
    stop = s.index('\\end{figure}', end) + len('\\end{figure}')
    return start, stop
def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:70], s.count(old))
    s = s.replace(old, new)

rep(r"\usetikzlibrary{positioning,arrows.meta,shapes.geometric}",
    r"\usetikzlibrary{positioning,arrows.meta,shapes.geometric,fit,backgrounds}")

# ---------- Figure "Our pipeline (FULL)": boxes take the height of the tallest text
a, b = block('fig:ours')
f = s[a:b]
cap = f[f.index('\\caption{'):]
FIG_OURS = r"""\begin{figure}[t]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[
  font=\scriptsize,
  stp/.style={inner sep=1.8mm, anchor=north west},
  frm/.style={draw=black!40, fill=black!2, rounded corners=1.5pt},
  frmo/.style={draw=teal!75!black, fill=teal!6, rounded corners=1.5pt},
  >={Stealth[length=2mm]}]
\node[draw=teal!75!black, fill=teal!6, rounded corners=1.5pt, text width=161.4mm, align=left, inner sep=1.8mm, anchor=north west] (s0) at (0,0)
  {\textbf{Stage 0, base model $M_0$:} \textcolor{black!55}{\textbf{CPR}} searches unknown objects with the pre-trained YOLO-World; the base model is trained like joint training, all parameters change \textcolor{teal!65!black}{\textbf{(D2)}}, with stage-length warm-up \textcolor{teal!65!black}{\textbf{(A1)}}, repeat-factor sampling \textcolor{teal!65!black}{\textbf{(A2)}} and aerial flips \textcolor{teal!65!black}{\textbf{(A6)}}.};
\node[stp] (d) at ([yshift=-4mm]s0.south west)
  {\parbox[t]{25mm}{\raggedright \textbf{1. Data $\mathcal{D}_t$}\\[0.6mm] Images that contain a class of $\mathcal{C}_t$; labels of $\mathcal{C}_t$ only.\\[1mm] \textcolor{teal!65!black}{\textbf{A2}} rare-class sampling\\ \textcolor{teal!65!black}{\textbf{A6}} flips}};
\node[stp] (p) at ([xshift=5.5mm]d.north east)
  {\parbox[t]{25mm}{\raggedright \textbf{2. Pseudo-labels}\\[0.6mm] $M_{t-1}$ labels old classes on $\mathcal{D}_t$ \textcolor{black!55}{\textbf{(CPR)}}.\\[1mm] \textcolor{teal!65!black}{\textbf{C2}}: per-class $\tau_c$ from 1-D 2-means of the scores, in $[0.1,0.5]$; one class per object.}};
\node[stp] (te) at ([xshift=5.5mm]p.north east)
  {\parbox[t]{25mm}{\raggedright \textbf{3. Stage teacher $M^s_t$}\\[0.6mm] Learns $\mathcal{C}_t$ alone, from YOLO-World.\\[1mm] \textcolor{teal!65!black}{\textbf{D1}}: all parameters train (no IKS).}};
\node[stp] (st) at ([xshift=5.5mm]te.north east)
  {\parbox[t]{25mm}{\raggedright \textbf{4. Student $M_t$}\\[0.6mm] Starts from $M_{t-1}$; only 12\,\% of kernels change \textcolor{black!55}{\textbf{(IKS)}}. Learns labels + pseudo-labels; distils from $M_{t-1}$ and $M^s_t$ \textcolor{black!55}{\textbf{(CAKD)}}.\\[1mm] \textcolor{teal!65!black}{\textbf{C3, E0, E1}}}};
\node[stp] (ev) at ([xshift=5.5mm]st.north east)
  {\parbox[t]{25mm}{\raggedright \textbf{5. Evaluate, hand over}\\[0.6mm] Test on $\bigcup_{i\le t}\mathcal{C}_i$; $M_t$ becomes the old model of stage $t+1$.}};
\node[fit=(d)(p)(te)(st)(ev), inner sep=0pt] (row) {};
\begin{pgfonlayer}{background}
\foreach \n/\f in {d/frm, p/frmo, te/frmo, st/frmo, ev/frm} \draw[\f] (\n.north west) rectangle (\n.east |- row.south);
\end{pgfonlayer}
\foreach \a/\b in {d/p, p/te, te/st, st/ev} \draw[->, black!55, thick] ([yshift=-9mm]\a.north east) -- ([yshift=-9mm]\b.north west);
\node[draw=black!40, rounded corners=1.5pt, text width=161.4mm, align=left, inner sep=1.8mm, anchor=north west] at ([yshift=-3.5mm]row.south -| d.west)
  {\textbf{Student loss:} $\mathcal{L}=\mathcal{L}_{det}(\text{labels, pseudo-labels, \textbf{C3} targets})+\tfrac{G}{2}\big[1000\,\mathcal{L}^{cls}_{old}+2\,\mathcal{L}^{box}_{old}+800\,\mathcal{L}^{cls}_{new}+\mathcal{L}^{box}_{new}\big]$, $G$ = number of GPUs (\textbf{E0}); frozen teachers with fixed BatchNorm statistics (\textbf{E1}). No image of an earlier stage is stored.};
\end{tikzpicture}}
"""
s = s[:a] + FIG_OURS + cap + s[b:]

# ---------- Figure "STAR-IOD vs ours": same, per lane
a, b = block('fig:star')
f = s[a:b]
cap = f[f.index('\\caption{'):]
def box(name, at, title, body, w=31):
    return "\\node[bx] (%s) at %s {\\parbox[t]{%dmm}{\\raggedright \\textbf{%s}\\\\[0.6mm] %s}};\n" % (name, at, w, title, body)
star = [("Teacher", r"One frozen teacher: the previous model $M_{t-1}$."),
        ("Pseudo-labels: CPG", r"Per class: scores $>0.3$ $\to$ 1-D 2-means $\to$ $\tau_c$ = lowest score of the high cluster. Drop if IoU $\ge 0.7$ with a real box."),
        ("Distillation", r"\textbf{STD}: class prototypes per object size + background, KL between inter-class affinities ($\times3$). \textbf{CRD}: logit and box KD on decoder layers."),
        ("Student training", r"$\mathcal{L}_{detr}+3\mathcal{L}_{STD}+\mathcal{L}_{CRD}$; no parameter selection described; 25 epochs per task.")]
ours = [("Teachers", r"Two frozen teachers: $M_{t-1}$ and the stage teacher $M^s_t$ (all parameters trained, D1)."),
        ("Pseudo-labels: CPR + C2", r"Per class: scores $\ge0.05$ $\to$ 1-D 2-means $\to$ $\tau_c$ = midpoint of the cluster means, in $[0.1,0.5]$. Drop if IoU $\ge 0.5$; one class per object."),
        ("Distillation", r"\textbf{CAKD}: embedding and GIoU KD from both teachers, weighted by teacher confidence (E0, E1). \textbf{C3}: old-model scores as targets on background."),
        ("Student training", r"Only 12\,\% of kernels change (IKS); base model fully trained (D2); A1, A2, A6; 20 epochs per stage.")]
t = r"""\begin{figure}[t]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[
  font=\scriptsize,
  bx/.style={inner sep=1.8mm, anchor=north west},
  fs/.style={draw=orange!55!black, fill=orange!6, rounded corners=1.5pt},
  fo/.style={draw=teal!75!black, fill=teal!6, rounded corners=1.5pt},
  lab/.style={align=left, text width=21mm, anchor=north west, font=\footnotesize\bfseries},
  >={Stealth[length=2mm]}]
\coordinate (lx) at (0,0); \coordinate (bx) at (24mm,0);
\node[lab, text=orange!55!black] (l1) at (0,0) {STAR-IOD\\[0.5mm]\normalfont\scriptsize Grounding DINO,\\DETR-style};
"""
names = ['s1', 's2', 's3', 's4']
for i, (ti, bo) in enumerate(star):
    at = "(24mm,0)" if i == 0 else "([xshift=5mm]%s.north east)" % names[i - 1]
    t += box(names[i], at, ti, bo)
t += r"""\node[fit=(s1)(s2)(s3)(s4), inner sep=0pt] (srow) {};
\coordinate (oy) at ([yshift=-5mm]srow.south);
\node[lab, text=teal!65!black] (l2) at (oy -| lx) {Ours (FULL)\\[0.5mm]\normalfont\scriptsize YOLO-World-X,\\one-stage};
"""
names = ['o1', 'o2', 'o3', 'o4']
for i, (ti, bo) in enumerate(ours):
    at = "(oy -| bx)" if i == 0 else "([xshift=5mm]%s.north east)" % names[i - 1]
    t += box(names[i], at, ti, bo)
t += r"""\node[fit=(o1)(o2)(o3)(o4), inner sep=0pt] (orow) {};
\begin{pgfonlayer}{background}
\foreach \n in {s1,s2,s3,s4} \draw[fs] (\n.north west) rectangle (\n.east |- srow.south);
\foreach \n in {o1,o2,o3,o4} \draw[fo] (\n.north west) rectangle (\n.east |- orow.south);
\end{pgfonlayer}
\foreach \a/\b in {s1/s2, s2/s3, s3/s4, o1/o2, o2/o3, o3/o4} \draw[->, black!55, thick] ([yshift=-9mm]\a.north east) -- ([yshift=-9mm]\b.north west);
\end{tikzpicture}}
"""
s = s[:a] + t + cap + s[b:]

# ---------- small flowchart fixes
rep(r"\node[lane] at (0,-30) {\textbf{Stage $t$}\\\textcolor{black!60}{$t=1,\dots,T$}};",
    r"\node[lane] at (0,-30) {\textbf{Stage $t$}\\\textcolor{black!60}{$t\ge1$}};")
rep(r"\node[text=black!60, anchor=north west] at (43,-41.5) {teacher and student outputs};",
    r"\node[text=black!60, anchor=north west, align=left] at (43,-41.5) {teacher and\\student outputs};")
rep(r"pb/.style={draw, rounded corners=1.5pt, align=center, text width=46mm,",
    r"pb/.style={draw, rounded corners=1.5pt, align=center, text width=54mm,")
open(dst, 'w', encoding='utf-8').write(s)
