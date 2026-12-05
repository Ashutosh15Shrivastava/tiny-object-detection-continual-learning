FIG_RUN = r"""
\begin{figure}[t]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[every node/.append style={execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}}, x=1mm, y=1mm, font=\scriptsize, >={Stealth[length=2mm]},
  base/.style={draw=black!40, fill=black!2, rounded corners=1.5pt, align=center, text width=25mm, minimum height=15mm, inner sep=1mm},
  ours/.style={base, draw=teal!75!black, fill=teal!6},
  term/.style={draw=teal!75!black, fill=white, rounded corners=3.5mm, align=center, text width=20mm, minimum height=9mm, inner sep=1mm},
  dec/.style={diamond, draw=black!70, fill=white, aspect=1.4, align=center, inner sep=0.4mm, font=\scriptsize\bfseries},
  lane/.style={anchor=west, align=left, text=teal!65!black},
  ar/.style={->, black!55, thick},
  lab/.style={font=\scriptsize\bfseries, text=black!60}]
\node[lane] at (0,0) {\textbf{Stage 0}\\\textcolor{black!60}{once}};
\node[lane] at (0,-30) {\textbf{Stage $t$}\\\textcolor{black!60}{$t=1,\dots,T$}};
\node[term] (start) at (31,0) {\textbf{Start}\\classes split into stages};
\node[base] (cpr) at (61,0) {\textbf{CPR}\\pre-trained YOLO-World labels unknown objects};
\node[ours] (m0) at (91,0) {\textbf{Train base model $M_0$}\\first classes + unknowns, all parameters\\\flowcomp{D2 A1 A2 A6}};
\node[base] (e0) at (121,0) {\textbf{Evaluate $M_0$}\\on the stage-0 classes};
\node[term] (end) at (181,0) {\textbf{End}\\final model $M_T$};
\node[ours] (pl) at (31,-30) {\textbf{Pseudo-labels}\\$M_{t-1}$ labels old classes on the new images\\\flowcomp{C2}};
\node[ours] (te) at (61,-30) {\textbf{Train stage teacher $M^s_t$}\\new classes only, all parameters\\\flowcomp{D1 A1 A2 A6}};
\node[base] (mg) at (91,-30) {\textbf{Merge weights}\\student $\leftarrow M_{t-1}$; frozen $M_{t-1}$ and $M^s_t$};
\node[ours] (st) at (121,-30) {\textbf{Train student $M_t$}\\IKS pass, then 20 epochs with CAKD\\\flowcomp{C3 E0 E1 A1 A2 A6}};
\node[base] (ev) at (151,-30) {\textbf{Evaluate $M_t$}\\on all classes seen so far};
\node[dec] (d) at (181,-30) {Last\\stage?};
\foreach \a/\b in {start/cpr, cpr/m0, m0/e0, pl/te, te/mg, mg/st, st/ev, ev/d} \draw[ar] (\a) -- (\b);
\draw[ar] (e0.south) -- (121,-15) -| (pl.north);
\node[lab, anchor=south west] at (32,-15) {$t=1$};
\draw[ar] (d.north) -- node[lab, right] {yes} (end.south);
\draw[ar] (d.south) -- (181,-48) -| (pl.south);
\node[lab, anchor=south] at (106,-48) {no: $t\leftarrow t+1$; $M_t$ becomes the old model};
\end{tikzpicture}}
\caption{Flowchart of one complete training run. Stage 0 is run once; stages $t=1,\dots,T$ repeat the lower row. Teal boxes are steps where one of our components acts (named in the box); grey boxes are kept from YOLO-IOD. Every step is resumable.}
\label{fig:flowrun}
\end{figure}
"""

FIG_STEP = r"""
\begin{figure}[t]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[every node/.append style={execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}}, x=1mm, y=1mm, font=\scriptsize, >={Stealth[length=2mm]},
  base/.style={draw=black!40, fill=black!2, rounded corners=1.5pt, align=center, minimum height=15mm, inner sep=1mm},
  ours/.style={base, draw=teal!75!black, fill=teal!6},
  io/.style={base, draw=black!70, fill=white},
  ar/.style={->, black!55, thick},
  lab/.style={font=\scriptsize\bfseries, text=black!60}]
\node[io, text width=18mm] (b) at (12,-21) {\textbf{Batch}\\stage-$t$ images, labels + pseudo-labels};
\node[base, text width=22mm] (bb) at (42,0) {\textbf{Student backbone + neck}\\image features};
\node[base, text width=28mm] (h0) at (77,0) {\textbf{Student head}\\predictions for all classes};
\node[ours, text width=28mm] (h1) at (77,-21) {\textbf{Old model's head}\\frozen $M_{t-1}$, on the student's features\\\flowcomp{E1}};
\node[ours, text width=28mm] (h2) at (77,-42) {\textbf{Stage teacher's head}\\frozen $M^s_t$, on the student's features\\\flowcomp{E1}};
\node[ours, text width=32mm] (l0) at (117,0) {\textbf{Detection loss $\mathcal{L}_{det}$}\\labels + pseudo-labels; old-model scores on background\\\flowcomp{C3}};
\node[base, text width=32mm] (l1) at (117,-21) {\textbf{KD old}\\$1000\,\mathcal{L}^{cls}+2\,\mathcal{L}^{box}$, weighted by the old model's top score};
\node[base, text width=32mm] (l2) at (117,-42) {\textbf{KD new}\\$800\,\mathcal{L}^{cls}+\mathcal{L}^{box}$};
\node[ours, text width=20mm] (tot) at (154,-21) {\textbf{Total loss}\\$\mathcal{L}_{det}+\tfrac{G}{2}\,\mathrm{KD}$\\\flowcomp{E0}};
\node[base, text width=20mm] (up) at (182,-21) {\textbf{Update (IKS)}\\only the selected 12\,\% of kernels change};
\draw[ar] (b.north) |- (bb.west);
\draw[ar] (bb) -- (h0);
\draw[ar] (58,0) |- (h1.west);
\draw[ar] (58,0) |- (h2.west);
\node[text width=24mm, align=center, text=black!60, anchor=north] at (42,-10) {features rescaled to each teacher's statistics};
\foreach \i in {0,1,2} \draw[ar] (h\i) -- (l\i);
\draw[ar] (l0.east) -| (tot.north);
\draw[ar] (l1) -- (tot);
\draw[ar] (l2.east) -| (tot.south);
\draw[ar] (tot) -- (up);
\draw[ar] (up.south) -- (182,-57) -| (b.south);
\node[lab, anchor=south] at (100,-57) {next batch};
\end{tikzpicture}}
\caption{Flowchart of one training step of the student $M_t$. The teachers are frozen and their normalisation layers keep their stored statistics (E1). Each KD term passes the student's features through a teacher's head and compares the result with that teacher's output on its own features. $G$ is the number of GPUs (E0). Teal: our components; grey: kept from YOLO-IOD.}
\label{fig:flowstep}
\end{figure}
"""

FIG_STAR = r"""
\begin{figure}[t]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[every node/.append style={execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}}, x=1mm, y=1mm, font=\scriptsize, >={Stealth[length=2mm]},
  base/.style={draw=black!40, fill=black!2, rounded corners=1.5pt, align=center, minimum height=16mm, inner sep=1mm},
  stc/.style={base, draw=orange!55!black, fill=orange!6},
  io/.style={base, draw=black!70, fill=white},
  ar/.style={->, black!55, thick},
  lab/.style={font=\scriptsize\bfseries, text=black!60}]
\node[io, text width=18mm] (im) at (12,0) {\textbf{Task-$t$ images}\\labels for the new classes};
\node[base, text width=22mm] (tc) at (42,0) {\textbf{Teacher}\\previous model, frozen};
\node[stc, text width=34mm] (cpg) at (81,0) {\textbf{CPG pseudo-labels}\\per-class $\tau_c$ from 1-D 2-means of scores $>0.3$; drop if IoU $\ge 0.7$ with a real box};
\node[base, text width=28mm] (tg) at (122,0) {\textbf{Training targets}\\new labels + pseudo-labels};
\node[base, text width=22mm] (sd) at (42,-24) {\textbf{Student}\\Grounding DINO};
\node[base, text width=28mm] (ld) at (122,-24) {\textbf{Detection loss $\mathcal{L}_{detr}$}\\of the student on the targets};
\node[stc, text width=34mm] (std) at (81,-62) {\textbf{STD (feature topology)}\\class prototypes per box size (S, M, L) + background; KL between teacher and student affinities};
\node[stc, text width=28mm] (crd) at (122,-62) {\textbf{CRD (responses)}\\old-class logits (KL) and boxes on all decoder layers, weighted by teacher confidence};
\node[io, text width=24mm] (tot) at (162,-43) {\textbf{Total loss}\\$\mathcal{L}_{detr}+3\,\mathcal{L}_{STD}+\mathcal{L}_{CRD}$};
\draw[ar] (im) -- (tc); \draw[ar] (tc) -- (cpg); \draw[ar] (cpg) -- (tg);
\draw[ar] (im.south) |- (sd.west);
\draw[ar] (tg) -- (ld);
\draw[black!35, thick] ([yshift=-4mm]tc.east) -- ++(3,0) coordinate (tk) -- (tk |- 0,-41);
\draw[black!55, thick] (sd.south) -- (42,-41) -- (122,-41);
\draw[ar] (81,-41) -- (std.north);
\draw[ar] (122,-41) -- (crd.north);
\node[text=black!60, anchor=north west] at (43,-41.5) {teacher and student outputs};
\draw[ar, preaction={draw=white, line width=3pt, -}] (sd) -- node[lab, above, pos=0.55] {predictions} (ld);
\draw[ar] (ld.east) -- (142,-24) |- ([yshift=3mm]tot.west);
\draw[ar] (crd.east) -- (142,-62) |- ([yshift=-3mm]tot.west);
\draw[ar] (std.south) -- (81,-80) -| (tot.south);
\end{tikzpicture}}
\caption{Flowchart of one task of STAR-IOD~\cite{stariod2026}, as described in its paper. A single frozen teacher, the previous model, supplies both the pseudo-labels (CPG, detailed in Figure~\ref{fig:flowpseudo}) and the distillation targets of STD and CRD. Orange: STAR-IOD's components; grey: standard steps.}
\label{fig:flowstar}
\end{figure}
"""

FIG_PSEUDO = r"""
\begin{figure}[t]
\centering
\resizebox{0.92\textwidth}{!}{%
\begin{tikzpicture}[every node/.append style={execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}}, x=1mm, y=1mm, font=\scriptsize, >={Stealth[length=2mm]}, node distance=4.5mm,
  pb/.style={draw, rounded corners=1.5pt, align=center, text width=46mm, minimum height=9mm, inner sep=1mm},
  stc/.style={pb, draw=orange!55!black, fill=orange!6},
  ours/.style={pb, draw=teal!75!black, fill=teal!6},
  res/.style={pb, draw=black!70, fill=white, font=\scriptsize\bfseries},
  term/.style={draw=black!70, fill=white, rounded corners=3mm, align=center, minimum height=6.5mm, inner sep=1.2mm},
  dec/.style={diamond, draw=black!70, fill=white, aspect=4, align=center, inner sep=0.3mm},
  ar/.style={->, black!55, thick},
  rej/.style={->, red!60!black, thick},
  lab/.style={font=\scriptsize\bfseries, text=black!60},
  dis/.style={font=\scriptsize, text=red!60!black, anchor=west}]
% STAR-IOD column
\node[font=\small\bfseries, text=orange!55!black] at (40,9) {STAR-IOD: CPG};
\node[term] (s0) at (40,0) {old model's predictions};
\node[dec, below=of s0] (s1) {score $>0.3$?};
\node[stc, below=of s1] (s2) {add to the class's score bank\\(up to 20{,}000 scores)};
\node[stc, below=of s2] (s3) {1-D 2-means on the bank\\$\tau_c$ = lowest score of the high cluster};
\node[dec, below=of s3] (s4) {score $\ge\tau_c$?};
\node[dec, below=of s4] (s5) {IoU with a real box $\ge 0.7$?};
\node[res, below=of s5] (s6) {pseudo-label};
\draw[ar] (s0) -- (s1);
\draw[ar] (s1) -- node[lab, right] {yes} (s2);
\draw[ar] (s2) -- (s3); \draw[ar] (s3) -- (s4);
\draw[ar] (s4) -- node[lab, right] {yes} (s5);
\draw[ar] (s5) -- node[lab, right] {no} (s6);
\foreach \n/\w in {s1/no, s4/no, s5/yes} \draw[rej] (\n.east) -- ++(5,0) node[dis] {\textbf{\w:} discard};
% our column
\node[font=\small\bfseries, text=teal!65!black] at (128,9) {Ours: CPR + C2};
\node[term] (o0) at (128,0) {old model's predictions};
\node[dec, below=of o0] (o1) {score $\ge0.05$ and IoU $<0.5$\\with every real box?};
\node[ours, below=of o1] (o2) {collect per class\\(fewer than 10 candidates: $\tau_c=0.1$)};
\node[ours, below=of o2] (o3) {1-D 2-means\\$\tau_c=\mathrm{clip}\big(\tfrac12(\mu_{low}+\mu_{high}),\,0.1,\,0.5\big)$};
\node[dec, below=of o3] (o4) {score $>\tau_c$?};
\node[ours, below=of o4] (o5) {one class per object\\class-agnostic NMS, IoU $>0.65$};
\node[res, below=of o5] (o6) {pseudo-label\\[-0.3mm]\normalfont its score becomes a soft target};
\draw[ar] (o0) -- (o1);
\draw[ar] (o1) -- node[lab, right] {yes} (o2);
\draw[ar] (o2) -- (o3); \draw[ar] (o3) -- (o4);
\draw[ar] (o4) -- node[lab, right] {yes} (o5);
\draw[ar] (o5) -- (o6);
\foreach \n in {o1, o4} \draw[rej] (\n.east) -- ++(5,0) node[dis] {\textbf{no:} discard};
\end{tikzpicture}}
\caption{Flowchart of how STAR-IOD (left) and our method (right) turn the previous model's predictions on a new image into pseudo-labels for old classes. Both choose a threshold $\tau_c$ per class by one-dimensional 2-means of the previous model's scores, the idea of STAR-IOD's CPG; they differ in the candidate floor, the threshold rule, the overlap test and the final class-agnostic suppression.}
\label{fig:flowpseudo}
\end{figure}
"""
