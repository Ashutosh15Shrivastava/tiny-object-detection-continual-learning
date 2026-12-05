NOTE_OUR_PIPELINE = """KEY MESSAGE
One picture of what FULL does: stage 0 builds a strong base model, then every later stage runs the same five steps, and each of our components acts at one place in that chain.

EXPLANATION
Stage 0 (top strip): CPR, kept from YOLO-IOD, first searches the images for "unknown" objects so that classes of later stages are not taught as background. The base model is then trained like joint training: every parameter may change (D2), with the stage-length warm-up (A1), repeat-factor sampling for rare classes (A2) and vertical/180-degree flips (A6).

Each later stage t:
1. Data: the images that contain a class of the new stage, with labels for the new classes only. A2 and A6 act here.
2. Pseudo-labels: the old model M(t-1) labels the old classes on these images (CPR). C2 replaces the fixed 0.1 threshold by a per-class threshold from 2-means of the scores, and keeps one class per object.
3. Stage teacher: a model trained on the new classes alone. D1 lets all of its parameters train.
4. Student: starts from M(t-1); IKS lets only 12 % of the kernels change; it learns the labels and pseudo-labels and copies both frozen teachers (CAKD). C3 changes its loss for old classes on background; E0 and E1 are the two distillation fixes.
5. The student is tested on all classes seen so far and becomes the old model of the next stage.

Bottom strip: the student's loss. L_det uses the real labels, the pseudo-labels and, with C3, the old model's scores as targets; the four distillation terms keep YOLO-IOD's weights 1000, 2, 800, 1, multiplied by G/2 (E0). No image of an earlier stage is stored.

TERMS ON THIS SLIDE
- Stage teacher: a temporary model that learns only the new classes; the student copies it, then it is discarded.
- IKS: kernel selection; only the most important convolution kernels may change.
- CAKD: distillation from the two teachers.
- Pseudo-label: a label produced by a model instead of a human.

IF YOU ARE ASKED
Q: Which step gives most of the gain?
A: On DIOR-IOD, C2 + C3 (steps 2 and 4) and D1 + D2 (stage 0 and step 3). On AI-TOD mostly D1 + D2, and the replay memory C1 when storing images is allowed.
Q: Why is A1 shown only at stage 0 and the teacher?
A: A1, A2 and A6 apply to every training run; the chips mark where they matter most."""

NOTE_STAR_VS_OURS = """KEY MESSAGE
Same benchmark rules, different machinery. STAR-IOD and our method share one idea, a per-class pseudo-label threshold from 2-means of the old model's scores, which STAR-IOD published first; everything else differs.

EXPLANATION
Detector: STAR-IOD is built on Grounding DINO, a transformer detector whose decoder queries each predict one object. We use YOLO-World-X, a one-stage real-time detector with 13,125 prior points at 800 px.

Pseudo-labels: both split each old class's scores into a low and a high group with 1-D 2-means. STAR-IOD (CPG) collects scores above 0.3, takes the lowest score of the high group as threshold and drops pseudo-boxes that overlap a real box by IoU 0.7 or more. Our C2 collects scores from 0.05, takes the midpoint of the two group means, limited to 0.1-0.5, drops pseudo-boxes overlapping a real box by IoU 0.5 or more (CPR) and keeps one class per object.

Distillation: STAR-IOD has one frozen teacher, the old model. STD builds class prototypes per object size (small, medium, large) plus a background prototype and makes the student reproduce the teacher's distance structure between them (KL divergence, weight 3); CRD distils logits and boxes. We distil from two frozen teachers (old model and stage teacher) with CAKD, and C3 keeps the old model's scores as targets on background.

Which weights train: the STAR-IOD paper describes no parameter selection. Our student changes only 12 % of kernels (IKS); our base model and stage teacher train fully (D1, D2).

Schedule: STAR-IOD 25 epochs per task, batch 4, one GPU. Ours 20 epochs per stage, 2 GPUs (1 GPU for 5+5+5+5).

TERMS ON THIS SLIDE
- Grounding DINO: a transformer (DETR-style) open-vocabulary detector.
- Prototype: the average feature of a class.
- KL divergence: a measure of how different two probability distributions are.

IF YOU ARE ASKED
Q: Isn't C2 the same as STAR-IOD's CPG?
A: The idea is the same and STAR-IOD published it first. Our rule (midpoint of the group means), range (0.05 floor, threshold within 0.1-0.5) and overlap test differ, and we add one-class-per-object NMS. On AI-TOD the old model's scores average only 0.14-0.27, so a 0.3 floor would discard most candidates there.
Q: Why is your number higher?
A: Partly the detector: our unchanged YOLO-IOD run already scores 38.9 on 5+5+5+5, above STAR-IOD's 36.9. On the same detector our components add +7.9 (10+10) and +10.6 (5+5+5+5)."""

C2_QA_OLD = """Q: Is C2 new?
A: Yes, the label-free per-class threshold is our mechanism. STAR-IOD also uses clustering for pseudo-labels, but on its own detector and design."""
C2_QA_NEW = """Q: Is C2 new?
A: Not the idea. STAR-IOD's pseudo-label generator (CPG) also sets a per-class threshold by splitting the old model's scores with 1-D 2-means, and it was published first. C2 differs in the rule (midpoint of the two group means, limited to 0.1-0.5), the candidate floor (0.05 instead of 0.3) and the added one-class-per-object NMS. Our contribution is applying it on YOLO-World scores of tiny objects and measuring its effect."""

WHATSNEW_REPL = [
    ("our contribution is two new mechanisms, a changed training regime, adapted techniques and fixes",
     "our contribution is one new mechanism, a changed training regime, adapted techniques and fixes"),
    ("New mechanisms: C2 (per-class pseudo-label thresholds found without labels) and C3 (old-model scores as targets for old classes on background).",
     "New mechanism: C3 (old-model scores as targets for old classes on background; related idea in MiB)."),
    ("Adapted from other work: A2 (repeat-factor sampling from LVIS), C1 (replay memory, a standard continual-learning tool), C4 (weight interpolation, from WiSE-FT).",
     "Adapted from other work: A2 (repeat-factor sampling from LVIS), C1 (replay memory, a standard continual-learning tool), C2 (per-class pseudo-label thresholds from 2-means of the old model's scores, the idea of STAR-IOD's CPG; our rule and range differ), C4 (weight interpolation, from WiSE-FT)."),
]

NOTE_FLOW_RUN = """KEY MESSAGE
A complete run is a fixed chain of steps: stage 0 once, then the same five steps for every later stage, until the last stage is reached.

EXPLANATION
Start: the classes are split into stages (for example 4+4 or 2+2+2+2), and the data of each stage is prepared.

Stage 0 runs once. CPR uses the pre-trained YOLO-World to find "unknown" objects (things that are not stage-0 classes), so that the base model does not learn them as background. The base model M0 is trained on the first classes plus these unknowns; with D2 every parameter may change. It is then evaluated on the stage-0 classes.

Every later stage t runs five steps:
1. Pseudo-labels: the previous model M(t-1) labels the old classes on the new images; C2 sets a threshold per class.
2. The stage teacher Ms(t) learns the new classes alone (all parameters, D1).
3. Merge: one start file is written that holds the student (initialised from M(t-1)) and frozen copies of the two teachers.
4. The student M(t) first measures which kernels matter (IKS importance pass), then trains for 20 epochs with distillation from both teachers.
5. M(t) is evaluated on every class seen so far.
Then the decision: if this was the last stage, M(T) is the final model; otherwise t increases and M(t) becomes the old model of the next stage.

Teal boxes are where our components act; beige boxes are YOLO-IOD's steps, unchanged. A1, A2 and A6 apply to every training run. Every step writes a log and a "done" marker, so an interrupted job resumes at the step it stopped in.

TERMS ON THIS SLIDE
- CPR: the unknown-object search (stage 0) and old-class pseudo-labelling (later stages) of YOLO-IOD.
- Merge weights: writing one checkpoint with the student and both teachers before student training.
- IKS importance pass: one pass over the stage's data that measures each kernel's gradient to choose which kernels may change.

IF YOU ARE ASKED
Q: How long does one run take?
A: On two A100 GPUs, Job A (seven AI-TOD experiments, each with 4+4 and 2+2+2+2, plus one DIOR-IOD baseline) took 31 hours in total.
Q: Is joint training part of this chart?
A: No. Joint training (all classes at once) is a separate single training used as the upper bound."""

NOTE_FLOW_STEP = """KEY MESSAGE
In every training step the student is compared three times: with the labels, with the old model and with the stage teacher; only 12 % of its kernels may change.

EXPLANATION
A batch of stage-t images with their labels and pseudo-labels goes through the student's backbone and neck. The student's own head makes predictions for all classes; L_det compares them with the labels and pseudo-labels, and with C3 the old model's scores become the targets for old classes on background.

The same student features, rescaled to each teacher's feature statistics, are also passed through the heads of the two frozen teachers. The old model's head output is compared with what the old model itself predicts on the image (KD old, weights 1000 for classes and 2 for boxes), and the stage teacher's head output with what the stage teacher predicts (KD new, weights 800 and 1). Each term is weighted by the teacher's top score at that point, so distillation concentrates where the teacher sees an object. E1 keeps the teachers' BatchNorm on its stored statistics so that the teachers really stay fixed.

The total loss is L_det plus the distillation terms times G/2 (E0, G = number of GPUs). The update changes only the kernels selected by IKS; all other weights are reset after every step. Then the next batch follows.

TERMS ON THIS SLIDE
- Backbone and neck: the part of the detector that turns the image into feature maps.
- Head: the last layers that turn features into class scores and boxes.
- BatchNorm: a layer that normalises features with running statistics.

IF YOU ARE ASKED
Q: Why pass the student's features through the teacher's head?
A: That is YOLO-IOD's cross-stage distillation (CAKD): the student's features must be good enough for the teacher's own head to reproduce the teacher's answers, which keeps the features compatible with the old knowledge.
Q: Which of these boxes are ours?
A: C3 (targets in L_det), E0 (G/2 factor) and E1 (teacher BatchNorm). The structure itself is YOLO-IOD's."""

NOTE_FLOW_STAR = """KEY MESSAGE
STAR-IOD keeps old knowledge with one frozen teacher, CPG pseudo-labels and two distillation losses (STD on feature topology, CRD on responses), all on Grounding DINO.

EXPLANATION
This chart follows the method description in the STAR-IOD paper.

Top row: the previous model (teacher, frozen) predicts on the task's images. CPG turns its predictions into pseudo-labels: for each old class it keeps a bank of scores above 0.3, splits them into two groups with 1-D 2-means, uses the lowest score of the high group as the threshold, and drops pseudo-boxes that overlap a real box by IoU 0.7 or more. The training targets are the new labels plus these pseudo-labels.

Middle row: the student (Grounding DINO) is trained with the detection loss L_detr on these targets.

Bottom row: two distillation losses compare teacher and student outputs. STD groups the decoder's query features by predicted box size (small, medium, large), builds a prototype (average feature) per old class plus a background prototype, computes the distances between prototypes and asks the student to reproduce the teacher's distance structure (KL divergence). CRD distils the old-class logits (KL) and the boxes, weighted by the teacher's confidence, on every decoder layer.

Total loss: L_detr + 3 x L_STD + L_CRD. The paper describes no restriction on which weights train.

TERMS ON THIS SLIDE
- Grounding DINO: a transformer detector in which each decoder query predicts one object.
- Prototype: the average feature vector of one class.
- Topology: here, the pattern of distances between the class prototypes.

IF YOU ARE ASKED
Q: What is the main structural difference to our method?
A: STAR-IOD distils from one teacher and constrains the feature geometry (STD); we distil from two teachers through their heads (CAKD), keep old-class scores on background (C3) and restrict which kernels change (IKS)."""

NOTE_FLOW_PSEUDO = """KEY MESSAGE
Both methods decide per class with a 2-means split of the old model's scores; the order of the checks, the bounds and the overlap rules differ.

EXPLANATION
Left, STAR-IOD's CPG: a prediction must score above 0.3 to enter its class's score bank (at most 20,000 scores). 1-D 2-means splits the bank into a low and a high group; the threshold is the lowest score of the high group. A prediction is kept if its score reaches the threshold and if it does not overlap a real box by IoU 0.7 or more.

Right, our CPR + C2: a prediction must score at least 0.05 and overlap every real box by IoU below 0.5 (CPR's rule). The candidates are collected per class; with fewer than 10 the threshold is 0.1. 1-D 2-means splits them, and the threshold is the midpoint of the two group means, kept between 0.1 and 0.5. Predictions above the threshold are kept, then a class-agnostic non-maximum suppression (IoU above 0.65) keeps one class per object. The pseudo-label keeps its score, which becomes a soft training target.

Why the bounds matter on tiny objects: on AI-TOD the old model's scores for old classes average only 0.14-0.27, so a candidate floor of 0.3 would remove most of them.

TERMS ON THIS SLIDE
- 1-D 2-means: k-means with two clusters on single numbers (the scores).
- Class-agnostic NMS: if two boxes of different classes cover the same object, only the higher-scoring one is kept.

IF YOU ARE ASKED
Q: Who had the idea first?
A: STAR-IOD's CPG. Our C2 uses the same idea with a different rule, range and overlap handling, on YOLO-World scores."""
