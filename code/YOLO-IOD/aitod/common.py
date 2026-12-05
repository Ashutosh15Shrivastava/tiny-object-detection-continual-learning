"""Shared constants, paths and small helpers for the AI-TOD pipeline."""
import datetime
import json
import os
import os.path as osp
import sys
import zipfile

# --------------------------------------------------------------------------
# Paths (taken from config.env; fall back to the location of this file)
# --------------------------------------------------------------------------
REPO_DIR = os.environ.get(
    'REPO_DIR', osp.dirname(osp.dirname(osp.abspath(__file__))))
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', osp.dirname(REPO_DIR))
DATASET_ROOT = os.environ.get('DATASET_ROOT',
                              osp.join(osp.dirname(PROJECT_ROOT),
                                       'AITOD_dataset'))
WEIGHTS_DIR = os.environ.get('WEIGHTS_DIR', osp.join(PROJECT_ROOT, 'weights'))
OUTPUTS_DIR = osp.join(PROJECT_ROOT, 'outputs')

AITOD_V2_FULL_ROOT = os.environ.get(
    'AITOD_V2_FULL_ROOT', osp.join(osp.dirname(PROJECT_ROOT),
                                   'AITOD_v2_full'))
COCO_ROOT = os.environ.get('COCO_ROOT', osp.join(osp.dirname(PROJECT_ROOT),
                                                 'COCO_dataset'))
V1_PROJECT_ROOT = os.environ.get(
    'V1_PROJECT_ROOT', osp.join(osp.dirname(PROJECT_ROOT), 'BTPNEWYOLOTEST'))
SHARED_DIR = osp.join(OUTPUTS_DIR, '_shared')
# V2: DIOR-IOD (STAR-IOD release) or the official DIOR (fallback); which
# copy is used is set in config.env (DIOR_SOURCE), see aitod/dior.py
DIOR_SOURCE = os.environ.get('DIOR_SOURCE', 'stariod')
DIOR_IOD_ROOT = os.environ.get('DIOR_IOD_ROOT', osp.join(
    osp.dirname(PROJECT_ROOT), 'DIOR_IOD_dataset'))
DIOR_ROOT = os.environ.get('DIOR_ROOT', osp.join(osp.dirname(PROJECT_ROOT),
                                                 'DIOR_dataset'))
# official DIOR only: which official split(s) form the training set
# (DIOR papers train on train+val and test on test; the split check
# run/check_dior_split.sh tells which one matches STAR-IOD's counts)
DIOR_OFFICIAL_TRAIN = os.environ.get('DIOR_OFFICIAL_TRAIN', 'trainval')

YOLOW_CKPT = osp.join(WEIGHTS_DIR, 'x_stage1-62b674ad.pth')
CLIP_DIR = osp.join(WEIGHTS_DIR, 'clip-vit-base-patch32')
BASE_800_CONFIG = osp.join(REPO_DIR, 'configs', 'aitod_base',
                           'yolov8_x_mask-refine_800.py')
BASE_640_CONFIG = osp.join(REPO_DIR, 'configs', 'coco_base',
                           'yolov8_x_mask-refine_640.py')
VOCAB_JSON = osp.join(REPO_DIR, 'data', 'texts', 'coco_class_unknown.json')
LOCO_RELEASE_SCRIPT = osp.join(REPO_DIR, 'script', 'loco_coco_split.py')

# --------------------------------------------------------------------------
# AI-TOD classes
# --------------------------------------------------------------------------
# Raw AI-TOD category names in AI-TOD id order (v1 ids 1..8 / v2 ids 0..7)
AITOD_RAW_NAMES = ['airplane', 'bridge', 'storage-tank', 'ship',
                   'swimming-pool', 'vehicle', 'person', 'wind-mill']
# Natural-language names given to YOLO-World (it reads class names as text)
RAW_TO_TEXT = {'storage-tank': 'storage tank',
               'swimming-pool': 'swimming pool',
               'wind-mill': 'windmill'}
AITOD_NAMES = [RAW_TO_TEXT.get(n, n) for n in AITOD_RAW_NAMES]

# --------------------------------------------------------------------------
# Incremental settings
# --------------------------------------------------------------------------
# order : class order (text names); groups are consecutive slices of it.
# For LoCo settings the grouping is computed from co-occurrence statistics
# in prepare_data.py (the order below is only the tie-break order).
ORDER_ID = list(AITOD_NAMES)
ORDER_7_1 = ['airplane', 'bridge', 'storage tank', 'ship', 'swimming pool',
             'vehicle', 'windmill', 'person']

SETTINGS = {
    'joint':      dict(protocol='joint', sizes=[8], order=ORDER_ID,
                       paper='joint training (upper bound)'),
    'c4_4':       dict(protocol='conventional', sizes=[4, 4], order=ORDER_ID,
                       paper='40+40'),
    'c7_1':       dict(protocol='conventional', sizes=[7, 1],
                       order=ORDER_7_1, paper='70+10'),
    'c2_2_2_2':   dict(protocol='conventional', sizes=[2, 2, 2, 2],
                       order=ORDER_ID, paper='20-20'),
    'loco4_4':    dict(protocol='loco', sizes=[4, 4], order=ORDER_ID,
                       paper='LoCo 40+40'),
    'loco7_1':    dict(protocol='loco', sizes=[7, 1], order=ORDER_ID,
                       paper='LoCo 70+10'),
    'loco2_2_2_2': dict(protocol='loco', sizes=[2, 2, 2, 2], order=ORDER_ID,
                        paper='LoCo 20-20'),
}
RUN_ORDER = ['joint', 'c4_4', 'c7_1', 'c2_2_2_2',
             'loco4_4', 'loco7_1', 'loco2_2_2_2']
for _v in SETTINGS.values():
    _v.setdefault('dataset', 'aitod')

# --------------------------------------------------------------------------
# MS COCO 2017 (YOLO-IOD's own benchmark), BTPYOLOAITOD
# --------------------------------------------------------------------------
# The 80 class names in COCO category-id order (= data/texts/coco_class_
# texts.json). Conventional splits take consecutive groups in this order,
# as the released split script (script/coco2017_split.py) does.
COCO_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
    'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
    'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv',
    'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
    'scissors', 'teddy bear', 'hair drier', 'toothbrush']


def _coco(protocol, sizes, paper, release_groups=None):
    return dict(dataset='coco', protocol=protocol, sizes=sizes,
                order=list(COCO_NAMES), paper=paper,
                release_groups=release_groups)


# YOLO-IOD Table 1 (conventional) and Table 2 (LoCo). LoCo groups are the
# fixed groups of the released script/loco_coco_split.py (read from it).
SETTINGS.update({
    'coco_joint': _coco('joint', [80], 'COCO joint training (upper bound)'),
    'coco_40_40': _coco('conventional', [40, 40], '40+40'),
    'coco_70_10': _coco('conventional', [70, 10], '70+10'),
    'coco_40_10x4': _coco('conventional', [40, 10, 10, 10, 10],
                          '40-10 (T5)'),
    'coco_40_20x2': _coco('conventional', [40, 20, 20], '40-20 (T3)'),
    'coco_20x4': _coco('conventional', [20, 20, 20, 20], '20-20 (T4)'),
    'coco_10x8': _coco('conventional', [10] * 8, '10-10 (T8)'),
    'coco_loco_40_40': _coco('loco', [40, 40], 'LoCo 40+40', 'g_40_40'),
    'coco_loco_70_10': _coco('loco', [70, 10], 'LoCo 70+10', 'g_70_10'),
    'coco_loco_40_10x4': _coco('loco', [40, 10, 10, 10, 10],
                               'LoCo 40-10 (T5)', 'g_40_10'),
    'coco_loco_40_20x2': _coco('loco', [40, 20, 20], 'LoCo 40-20 (T3)',
                               'g_40_20'),
    'coco_loco_20x4': _coco('loco', [20, 20, 20, 20], 'LoCo 20-20 (T4)',
                            'g_20_20'),
    'coco_loco_10x8': _coco('loco', [10] * 8, 'LoCo 10-10 (T8)', 'g_10_10'),
})

# --------------------------------------------------------------------------
# V2: DIOR-IOD (remote-sensing class-incremental detection), STAR-IOD
# protocol (arXiv 2605.20738, Table 1 and Sec. 5.2): 20 classes, two-step
# 10+10 and multi-step 5+5+5+5 with THEIR class order and groups; stage t
# trains on the images that contain a stage-t class (only new +
# co-occurrence; images with only old classes are left out), with stage-t
# labels only; COCO mAP 0.5:0.95 (maxDets 100) on the test set.
# Names below are the text prompts given to YOLO-World (natural English);
# aitod/dior.py maps the raw DIOR / STAR-IOD names onto them.
# --------------------------------------------------------------------------
DIOR_NAMES = ['airplane', 'airport', 'baseball field', 'basketball court',
              'bridge', 'chimney', 'dam', 'expressway service area',
              'expressway toll station', 'golf course', 'ground track field',
              'harbor', 'overpass', 'ship', 'stadium', 'storage tank',
              'tennis court', 'train station', 'vehicle', 'windmill']
# STAR-IOD Table 1 (two-step 10+10): task 1 then task 2, in their order
ORDER_DIOR_10_10 = ['airplane', 'airport', 'bridge',
                    'expressway service area', 'expressway toll station',
                    'harbor', 'overpass', 'ship', 'train station', 'vehicle',
                    'baseball field', 'basketball court', 'chimney', 'dam',
                    'golf course', 'ground track field', 'stadium',
                    'storage tank', 'tennis court', 'windmill']
# STAR-IOD Sec. 5.2 multi-step 5+5+5+5 (T1..T4, in their order)
ORDER_DIOR_5X4 = ['airplane', 'airport', 'bridge', 'expressway service area',
                  'expressway toll station',
                  'baseball field', 'basketball court', 'golf course',
                  'chimney', 'dam',
                  'ground track field', 'stadium', 'storage tank',
                  'tennis court', 'windmill',
                  'harbor', 'overpass', 'ship', 'train station', 'vehicle']
# STAR-IOD Table 1: instances per class (train, test). The split check
# (aitod/check_dior_split.py) must reproduce these EXACTLY.
STAR_IOD_TABLE1 = {
    'airplane': (1888, 8212), 'airport': (662, 666),
    'bridge': (1367, 2589), 'expressway service area': (1080, 1085),
    'expressway toll station': (610, 688), 'harbor': (2364, 3105),
    'overpass': (1330, 1782), 'ship': (27351, 35186),
    'train station': (501, 509), 'vehicle': (13725, 26640),
    'baseball field': (2384, 3434), 'basketball court': (1077, 2146),
    'chimney': (649, 1031), 'dam': (512, 538), 'golf course': (511, 575),
    'ground track field': (1162, 1885), 'stadium': (595, 672),
    'storage tank': (3042, 23361), 'tennis court': (4898, 7343),
    'windmill': (2365, 2998)}
# STAR-IOD Sec. 5.2: share of co-occurrence images in the incremental
# training data (reported for DIOR-IOD; printed by the split check)
STAR_IOD_COOCCURRENCE_DIOR = 0.235


def _dior(protocol, sizes, order, paper):
    return dict(dataset='dior', protocol=protocol, sizes=sizes,
                order=list(order), paper=paper)


SETTINGS.update({
    'dior_joint': _dior('joint', [20], ORDER_DIOR_10_10,
                        'DIOR joint training (upper bound)'),
    'dior_10_10': _dior('conventional', [10, 10], ORDER_DIOR_10_10,
                        'STAR-IOD DIOR-IOD 10+10'),
    'dior_5x4': _dior('conventional', [5, 5, 5, 5], ORDER_DIOR_5X4,
                      'STAR-IOD DIOR-IOD 5+5+5+5'),
})

# --------------------------------------------------------------------------
# Datasets / protocols
#   aitod      : AI-TOD-v2 train -> val (all ablations; comparable with v1)
#   aitod_test : AI-TOD-v2 trainval -> test (final numbers, comparable with
#                the literature); 'best' is picked on a held-out 3 % slice of
#                trainval that is NOT trained on; the test set is never used
#                for any choice
#   coco       : MS COCO 2017 train -> val, exactly as YOLO-IOD
# --------------------------------------------------------------------------
DATASETS = {
    'aitod': dict(settings_of='aitod', base_config=BASE_800_CONFIG,
                  max_dets=(1, 100, 1500), size_protocol='aitod',
                  joint='joint', class_names=AITOD_NAMES),
    'aitod_test': dict(settings_of='aitod', base_config=BASE_800_CONFIG,
                       max_dets=(1, 100, 1500), size_protocol='aitod',
                       joint='joint', class_names=AITOD_NAMES,
                       heldout_share=0.03, heldout_seed=0),
    'coco': dict(settings_of='coco', base_config=BASE_640_CONFIG,
                 max_dets=(1, 10, 100), size_protocol='coco',
                 joint='coco_joint', class_names=COCO_NAMES),
    # V2: DIOR-IOD, STAR-IOD protocol: train -> test, COCO metric
    # (maxDets 100, COCO size ranges), native 800 px images. The final
    # numbers of every stage come from the TEST set (test_part{t}.json,
    # evaluate.py --test-ann). The validation runs inside the trainings
    # (epochs 10 and 20, monitoring only; 'best' is never used, the next
    # stage and all reports use the last checkpoint) use a fixed seeded
    # subset of monitor_images test images, so they cost minutes, not
    # hours. Nothing is ever chosen on the test set.
    'dior_iod': dict(settings_of='dior', base_config=BASE_800_CONFIG,
                     max_dets=(1, 10, 100), size_protocol='coco',
                     joint='dior_joint', class_names=DIOR_NAMES,
                     monitor_images=500, monitor_seed=0),
}


def dataset_settings(dataset):
    kind = DATASETS[dataset]['settings_of']
    return [k for k, v in SETTINGS.items() if v['dataset'] == kind]
SMOKE_ORDER = ['joint', 'c4_4', 'c2_2_2_2']
SMOKE_ORDER_DIOR = ['dior_joint', 'dior_10_10', 'dior_5x4']

# A LoCo stage with fewer training images than this is considered degenerate
# and that LoCo setting is skipped (reason written to the manifest).
LOCO_MIN_STAGE_IMAGES = 50

# --------------------------------------------------------------------------
# Hyper-parameters (paper / released code) and our run settings
# --------------------------------------------------------------------------
HP = dict(
    img_scale=800,            # native AI-TOD resolution (paper/code: 640)
    max_epochs=20,            # paper: 20 epochs per stage
    close_mosaic_epochs=10,   # paper: mosaic disabled after epoch 10
    base_lr=2e-4,             # paper: 2e-4 neck/head, backbone x0.1 = 2e-5
    weight_decay=0.05,
    # released code: 4 GPUs x 16 img (base / current-stage teacher / joint)
    #                4 GPUs x 12 img (incremental task model)
    ref_total_batch={'base': 64, 'teacher': 64, 'joint': 64, 'task': 48},
    per_gpu_batch={'base': 16, 'teacher': 16, 'joint': 16, 'task': 12},
    # IKS kernel-selection ratio K. Paper: 20% in the base stage, 12% in the
    # incremental stage (Fig. 4 / implementation details). The released 40+40
    # configs use gps_ratio=0.8 everywhere; we follow the PAPER. The current-
    # stage teacher starts from the pre-trained model like the base stage,
    # so it uses the base-stage value. up_ratio (per-layer cap) as released.
    gps_ratio={'base': 0.20, 'teacher': 0.20, 'task': 0.12, 'cpr': 0.20},
    up_ratio=0.8,
    num_clusters=30,               # CPR clusters used for COCO 40+40
    cpr_skip_scores=0.5, cpr_score_threshold=0.5, cpr_iou_threshold=0.5,
    ps_score_thr=0.1, ps_iou_thr=0.5,   # pseudo_label_sc.py defaults
    max_per_img=1500,              # AI-TOD evaluation uses maxDets=1500
    val_interval=10,               # validate at epochs 10 and 20 only
    max_keep_ckpts=2,
    seed=0,
    # ---- speed (1 Dec 2026, engineering only: training is unchanged) ----
    # train_val=False: no validation INSIDE the trainings (val_begin =
    # max_epochs + 1). It was monitoring only: 'best' is never used
    # (OPTIONS use_best_for_next_stage=False) and every reported number
    # comes from the separate evaluation steps (s{t}_eval, joint/eval), which
    # on AI-TOD repeated the epoch-20 validation exactly.
    train_val=False,
    # checkpoint every 5 epochs (+ always the last one). Only resuming after
    # a stop (2-day limit, crash) repeats up to 4 more epochs.
    save_epoch_intervals=5,
    # DDP without the per-iteration search for unused parameters. The IKS
    # freezing is applied before DDP is built (aitod/train.py). If a
    # training still has an unused parameter, DDP stops it at once and the
    # pipeline repeats that training with True (pipeline.step_train).
    find_unused_parameters=False,
)
SMOKE_HP = dict(max_epochs=2, close_mosaic_epochs=1, val_interval=1,
                save_epoch_intervals=1,   # resume test needs epoch_1.pth
                per_gpu=2, accum=1, train_imgs_per_class=4,
                val_imgs_per_class=2,
                # smoke runs on GPUs that are shared with running jobs:
                # only small images (few objects) and a hard GPU-memory cap
                max_objs_per_img=40, gpu_mem_gb=16)


# ==========================================================================
# BTPYOLOAITOD: switchable improvements
# --------------------------------------------------------------------------
# Every improvement has its own on/off switch. The defaults below are ALL
# OFF, and with everything OFF the pipeline is identical to v1
# (BTPNEWYOLOTEST): same generated configs, same steps, same numbers up to
# GPU non-determinism. Experiments (below) turn switches on by name.
# The parameters of a switch are only used when it is ON. Formulas and
# reasons: METHODS_EXPLAINED.md.
# ==========================================================================
IMPROVE = dict(
    # ---- A: mainly for AI-TOD (tiny objects, small / rare stages) -------
    stage_warmup=False,     # A1 warm-up capped to a share of the stage
    rfs=False,              # A2 repeat-factor sampling of rare classes
    nwd=False,              # A3 NWD blended with IoU in the label assigner
    tiny_assign=False,      # A3b positives for boxes smaller than a stride
    aerial_vocab=False,     # A4 aerial vocabulary (+ threshold) for CPR
    p2_head=False,          # A5 extra stride-4 detection level
    # ---- B: general continual-learning improvements ---------------------
    adaptive_pseudo=False,  # B1 class-adaptive pseudo-label thresholds
    adaptive_iks=False,     # B2 IKS ratio from the importance mass
    scale_kd=False,         # B3 size-weighted distillation (CAKD weights)
    # ---- C (V2, 24 Nov): forgetting of old classes in later stages -------
    replay=False,           # C1 class-balanced exemplar replay (DECLARED
                            #    variant: not exemplar-free)
    precise_pseudo=False,   # C2 precision-first old-class pseudo-labels
    old_score_protect=False,  # C3 old-class channels: no background
                              #    training, dense old-score distillation
    weight_interp=False,    # C4 weight interpolation old/new (evaluation
                            #    only; trainings unchanged)
    # ---- D (V2, 26 Nov): stronger first-stage model and teacher --------
    strong_base_teacher=False,  # D1 base IKS ratio 0.8 (released value);
                                #    current-stage teacher fully trained
    full_base=False,        # D2 base stage trained fully (no IKS, like
                            #    joint): all kernels, BN, biases, stem,
                            #    contrastive head
    # ---- E (V2, 26 Nov): distillation engineering ----------------------
    kd_gpu_norm=False,      # E0 distillation losses x (GPUs / 2): the same
                            #    distillation : detection balance on 1 and
                            #    2 GPUs (no change on 2 GPUs)
    teacher_bn_eval=False,  # E1 BN layers of both frozen teachers stay in
                            #    eval mode (running statistics, no drift)
    # ---- A6 (V2, 26 Nov): augmentation for aerial images ----------------
    aerial_flip=False,      # A6 horizontal + vertical + diagonal flips
)

# Short ids used in experiment names and reports
IMPROVE_IDS = dict(stage_warmup='A1', rfs='A2', nwd='A3', tiny_assign='A3b',
                   aerial_vocab='A4', p2_head='A5', adaptive_pseudo='B1',
                   adaptive_iks='B2', scale_kd='B3', replay='C1',
                   precise_pseudo='C2', old_score_protect='C3',
                   weight_interp='C4', strong_base_teacher='D1',
                   full_base='D2', kd_gpu_norm='E0', teacher_bn_eval='E1',
                   aerial_flip='A6')

# Parameters of each improvement (used only when its switch is ON).
# Formulas: METHODS_EXPLAINED.md.
IMPROVE_HP = dict(
    # A1: warm-up length = min(v1 warm-up, ratio x all iterations of the
    #     stage), counted in loader iterations of THIS run (so it follows the
    #     real stage length, the GPU count and any OOM batch change).
    #     ratio 0.15 = the 3 of 20 epochs that the YOLOv5 schedule itself
    #     warms up: long stages keep exactly the v1 warm-up, only stages
    #     that the 2000-iteration minimum stretched (up to 100 % of the
    #     stage) are shortened to 15 %.
    stage_warmup=dict(ratio=0.15),
    # A2: image repeat factor r = max(1, sqrt(thr / f_c)) over the classes c
    #     of the image (f_c = share of the stage's training images that
    #     contain class c; ground truth only), capped at max_repeat; the
    #     fractional part is rounded at random with a fixed seed
    rfs=dict(thr=0.2, max_repeat=4.0, seed=0),
    # A3: overlap used by the task-aligned assigner
    #     = (1 - weight) * CIoU + weight * NWD,  NWD = exp(-W2 / constant)
    #     constant = 12.8 px (average absolute object size of AI-TOD)
    nwd=dict(weight=0.5, constant=12.8),
    # A3b: a ground-truth box that contains no prior centre at all gets its
    #      k nearest priors of the finest level as candidates
    tiny_assign=dict(k=4),
    # A4: CPR vocabulary of aerial object names + lower CPR thresholds
    aerial_vocab=dict(vocab='aerial_class_unknown.json', skip_scores=0.3,
                      score_threshold=0.3),
    # A5: stride-4 level built from backbone stage 1 + upsampled P3
    p2_head=dict(p2_in_channels=128, p2_out_channels=256),
    # B1: threshold of old class c = clip(base_thr * m_c / mean_k m_k,
    #     min_thr, max_thr), m_c = mean score of the old model's class-c
    #     detections (score >= min_thr) on the new stage's images
    adaptive_pseudo=dict(base_thr=0.1, min_thr=0.05, max_thr=0.5),
    # B2: IKS base ratio K chosen so that the selected kernels hold the
    #     calibrated share of importance (mean over layers), with
    #     K in [lo, hi] x paper ratio; the share comes from the v1 runs
    #     (aitod/calibrate_iks.py)
    adaptive_iks=dict(lo=0.5, hi=2.0),
    # B3: distillation weight of an anchor x clip((s_ref / s)^gamma, 1,
    #     w_max), s = sqrt(w*h) of the teacher box in pixels; the weights are
    #     rescaled so the total distillation strength is unchanged
    scale_kd=dict(s_ref=32.0, gamma=1.0, w_max=4.0),
    # C1: memory for stage t = images of the earlier stages' training sets
    #     that are NOT in stage t's set; size = ceil(share x that pool),
    #     raised if needed so every old class has >= min_per_class memory
    #     images (all of them if it has fewer); rarest class first, seeded.
    #     Memory images keep their own (old-class) ground truth; the old
    #     model's pseudo-labels and the current-stage teacher's new-class
    #     pseudo-labels are added on them like on every other image.
    replay=dict(share=0.05, min_per_class=20, seed=0),
    # C2: per old class, the old model's candidate scores (>= collect_thr,
    #     not overlapping ground truth) are split into two clusters with
    #     1-D k-means (k=2); threshold = midpoint of the two centres,
    #     clipped to [floor, ceil]. floor = v1's 0.1, so C2 never keeps
    #     MORE boxes than v1. Fewer than min_candidates -> floor.
    #     After thresholding, a class-agnostic NMS (IoU > agnostic_iou)
    #     keeps only the highest-scoring old class per object (the detector
    #     uses multi_label=True, so one box could get several old classes).
    precise_pseudo=dict(collect_thr=0.05, floor=0.1, ceil=0.5,
                        min_candidates=10, agnostic_iou=0.65),
    # C3: incremental model, classification loss of the OLD-class score
    #     channels: where an anchor is not a positive of that class (no
    #     ground truth / pseudo-label), the target is the old model's score
    #     of that class at the same anchor instead of 0 (soft target,
    #     dense distillation on every anchor). weight scales these
    #     replaced terms (1.0 = same weight as the original negatives).
    old_score_protect=dict(weight=1.0),
    # C4: theta = alpha x theta_old + (1 - alpha) x theta_new for every
    #     shared parameter of the final incremental model (model and EMA
    #     weights), evaluated on the same test data as the final stage
    weight_interp=dict(alphas=[0.2, 0.4]),
    # D1: the base stage keeps the released YOLO-IOD IKS ratio 0.8 (the
    #     paper's 0.2 limits how much of the pre-trained model adapts); the
    #     current-stage teacher (only used as a CAKD teacher, discarded after
    #     the stage) is trained without IKS, like joint training. The
    #     incremental (task) model keeps IKS 0.12.
    strong_base_teacher=dict(base_gps_ratio=0.8, teacher='full'),
    # D2: the base stage uses the standard training loop of joint training
    #     (IKS freezes every 1-D parameter, the stem and the contrastive
    #     head, so an IKS base cannot re-calibrate them to the new domain).
    #     With D2 ON, D1's base_gps_ratio is not used.
    full_base=dict(),
    # E0: the head multiplies the detection losses by the GPU count, the
    #     distillation losses are per-GPU sums -> distillation : detection
    #     = 1 / GPUs. E0 multiplies the distillation losses by
    #     GPUs / ref_gpus, so every run has the balance of a ref_gpus run
    #     (ref 2 = our 2-GPU runs, which stay unchanged).
    kd_gpu_norm=dict(ref_gpus=2),
    # E1: no parameters. A one-batch diagnostic ([E1] line in the task log)
    #     prints the old model's mean max score in BN train vs eval mode.
    teacher_bn_eval=dict(),
    # A6: mmdet RandomFlip, each direction with this probability
    #     (0.25 x 3: none / h / v / h+v equally likely). Boxes stay exact.
    aerial_flip=dict(prob=0.25),
)

# A4: names that mean the same object as an AI-TOD class. While a class is
# a class of the CURRENT stage, CPR must not call its synonyms "unknown"
# (they are known). Names of FUTURE classes stay in the vocabulary on
# purpose, exactly like YOLO-IOD's COCO vocabulary contains all 80 COCO
# names: CPR is meant to find objects of classes that come later.
AITOD_SYNONYMS = {
    'airplane': ['airplane', 'plane', 'aircraft', 'small aircraft',
                 'cargo plane', 'fixed-wing aircraft', 'jet', 'airliner',
                 'passenger plane', 'fighter jet'],
    'bridge': ['bridge', 'overpass', 'viaduct', 'footbridge'],
    'storage tank': ['storage tank', 'oil tank', 'tank', 'water tank',
                     'fuel tank', 'silo'],
    'ship': ['ship', 'boat', 'vessel', 'sailboat', 'motorboat', 'speedboat',
             'tugboat', 'barge', 'fishing boat', 'ferry', 'yacht',
             'container ship', 'oil tanker', 'cargo ship', 'warship',
             'passenger ship', 'kayak', 'canoe'],
    'swimming pool': ['swimming pool', 'pool'],
    'vehicle': ['vehicle', 'car', 'van', 'bus', 'truck', 'pickup truck',
                'cargo truck', 'dump truck', 'trailer', 'tractor',
                'truck tractor', 'excavator', 'bulldozer', 'cement mixer',
                'crane truck', 'utility truck', 'ambulance', 'taxi', 'suv',
                'minivan', 'jeep', 'motorcycle', 'tricycle', 'forklift'],
    'person': ['person', 'pedestrian', 'people', 'man', 'woman', 'child'],
    'windmill': ['windmill', 'wind turbine'],
}

# Switches whose code exists. Turning on a switch that is not implemented
# yet stops the pipeline at start-up instead of silently doing nothing.
IMPLEMENTED = set(IMPROVE)

# Pipeline options that are NOT improvements (engineering only)
OPTIONS = dict(
    # Next stage starts from the 'best' checkpoint (best validation AP of
    # epochs 10 and 20) instead of the last one. OFF = v1 behaviour (last).
    use_best_for_next_stage=False,
)


def resolve_improve(overrides=None):
    """Full switch dict for an experiment (defaults + overrides), checked."""
    imp = dict(IMPROVE)
    for k, v in (overrides or {}).items():
        if k not in imp:
            raise KeyError(f'unknown improvement switch {k!r} '
                           f'(known: {sorted(imp)})')
        imp[k] = bool(v)
    todo = [k for k, v in imp.items() if v and k not in IMPLEMENTED]
    if todo:
        raise NotImplementedError(
            f'improvement switch(es) {todo} are ON but not implemented yet')
    return imp


def improve_tag(imp):
    """'all OFF (v1)' or e.g. 'A1+B2' for logs and reports."""
    on = [IMPROVE_IDS[k] for k, v in imp.items() if v]
    return '+'.join(on) if on else 'all OFF (v1)'


# --------------------------------------------------------------------------
# Experiments: what one sbatch job runs.
#   sbatch run/run_all.sbatch <experiment>
# dataset   : 'aitod' (COCO is added in stage 6)
# settings  : which incremental settings (keys of SETTINGS), in run order
# improve   : switches turned ON (everything else stays OFF)
# joint_ref : experiment whose joint result is used for AbsGap / RelGap when
#             this experiment does not train its own joint model
# reuse_from: experiment whose finished steps may be reused when they are
#             provably identical (same generated config and same inputs)
# Outputs: outputs/<experiment>/. Results: outputs/<experiment>/results/.
# --------------------------------------------------------------------------
ABLATION_BOTH = ['c4_4', 'c2_2_2_2']   # short stages matter (A1, A2)
ABLATION_44 = ['c4_4']


def _abl(switch, settings):
    return dict(dataset='aitod', settings=list(settings),
                improve={switch: True}, joint_ref='aitod_baseline',
                reuse_from='aitod_baseline')


EXPERIMENTS = {
    # all OFF: re-run of v1 (also measures run-to-run noise against v1)
    'aitod_baseline': dict(dataset='aitod',
                           settings=['joint'] + ABLATION_BOTH, improve={},
                           joint_ref=None, reuse_from=None),
    'aitod_A1_stage_warmup': _abl('stage_warmup', ABLATION_BOTH),
    'aitod_A2_rfs': _abl('rfs', ABLATION_BOTH),
    'aitod_A3_nwd': _abl('nwd', ABLATION_44),
    'aitod_A3b_tiny_assign': _abl('tiny_assign', ABLATION_44),
    'aitod_A4_aerial_vocab': _abl('aerial_vocab', ABLATION_44),
    'aitod_A5_p2_head': _abl('p2_head', ABLATION_44),
    'aitod_B1_adaptive_pseudo': _abl('adaptive_pseudo', ABLATION_44),
    # B2 on both: the adaptive ratio matters most where stage sizes differ
    'aitod_B2_adaptive_iks': _abl('adaptive_iks', ABLATION_BOTH),
    'aitod_B3_scale_kd': _abl('scale_kd', ABLATION_44),
    'aitod_all_on': dict(dataset='aitod', settings=list(ABLATION_BOTH),
                         improve={k: True for k in IMPROVE},
                         joint_ref='aitod_baseline',
                         reuse_from='aitod_baseline'),
    # the complete v1 experiment (all settings of v1, all OFF); not part of
    # the plan (v1 results exist), kept to reproduce v1 if ever needed
    'aitod_v1_full': dict(dataset='aitod', settings=list(RUN_ORDER),
                          improve={}, joint_ref=None, reuse_from=None),
}

# Switches of the best AI-TOD combination: FILL IN after the ablations
# (decided from the results). Experiments that use it refuse to run while
# it is empty.
BEST_AITOD_SWITCHES = []
# Switches of the improved method on COCO. Provisional: the B improvements
# (general continual learning) and A1 (only changes stages shorter than
# 10x the v1 warm-up). Update after the AI-TOD ablations.
BEST_COCO_SWITCHES = ['stage_warmup', 'adaptive_pseudo', 'adaptive_iks',
                      'scale_kd']
COCO_RELEASED_IKS = {'base': 0.8, 'teacher': 0.8, 'task': 0.8, 'cpr': 0.8}

EXPERIMENTS.update({
    # ---- AI-TOD, best combination (step 2 of the plan) -------------------
    'aitod_best': dict(dataset='aitod', settings=['joint', 'c7_1', 'c4_4',
                                                  'c2_2_2_2'],
                       improve='BEST_AITOD', joint_ref=None,
                       reuse_from=None),
    # ---- AI-TOD trainval -> test (final, comparable with literature) -----
    'aitodtest_baseline': dict(dataset='aitod_test',
                               settings=['joint', 'c4_4', 'c7_1',
                                         'c2_2_2_2'], improve={},
                               joint_ref=None, reuse_from=None),
    'aitodtest_best': dict(dataset='aitod_test',
                           settings=['joint', 'c4_4', 'c7_1', 'c2_2_2_2'],
                           improve='BEST_AITOD', joint_ref=None,
                           reuse_from='aitodtest_baseline'),
    # ---- MS COCO ---------------------------------------------------------
    'coco_joint': dict(dataset='coco', settings=['coco_joint'], improve={},
                       joint_ref=None, reuse_from=None),
    # (1) unchanged YOLO-IOD, paper IKS ratios 20 % / 12 % (target 53.0)
    'coco_yoloiod_40_40': dict(dataset='coco', settings=['coco_40_40'],
                               improve={}, joint_ref='coco_joint',
                               reuse_from=None),
    #     same with the released ratio 0.8 (only if (1) is far from 53.0)
    'coco_yoloiod_40_40_r08': dict(dataset='coco', settings=['coco_40_40'],
                                   improve={}, joint_ref='coco_joint',
                                   reuse_from=None,
                                   hp_override={'gps_ratio':
                                                COCO_RELEASED_IKS}),
    # (2) improved method
    'coco_improved_40_40': dict(dataset='coco', settings=['coco_40_40'],
                                improve='BEST_COCO', joint_ref='coco_joint',
                                reuse_from='coco_yoloiod_40_40'),
    'coco_improved_70_10': dict(dataset='coco', settings=['coco_70_10'],
                                improve='BEST_COCO', joint_ref='coco_joint',
                                reuse_from=None),
    # (3) multi-step (most headroom)
    'coco_improved_20x4': dict(dataset='coco', settings=['coco_20x4'],
                               improve='BEST_COCO', joint_ref='coco_joint',
                               reuse_from=None),
    'coco_improved_10x8': dict(dataset='coco', settings=['coco_10x8'],
                               improve='BEST_COCO', joint_ref='coco_joint',
                               reuse_from=None),
    # LoCo (paper Table 2)
    'coco_yoloiod_loco_40_40': dict(dataset='coco',
                                    settings=['coco_loco_40_40'], improve={},
                                    joint_ref='coco_joint', reuse_from=None),
    'coco_improved_loco_40_40': dict(dataset='coco',
                                     settings=['coco_loco_40_40'],
                                     improve='BEST_COCO',
                                     joint_ref='coco_joint',
                                     reuse_from='coco_yoloiod_loco_40_40'),
})

# ==========================================================================
# V2 experiments (plan BTP_PLAN_TRACKAB_24NOV.md, 24 Nov 2026)
#   gpus: number of GPUs the experiment must run on (default 2). Runs that
#         are compared with each other use the same GPU count; the pipeline
#         refuses another count, run/submit.sh asks Slurm for it.
#   "Our method" = A1 + A2 (stage warm-up + repeat-factor sampling), the
#   two switches proven on AI-TOD, plus the C switches being tested.
# ==========================================================================
OURS = {'stage_warmup': True, 'rfs': True}
# FULL (26 Nov): the candidate for the headline numbers (SOTA comparison):
#   D1 + D2 (fully trained base and teacher), C2 + C3 (old-class
#   protection), E1 (teacher BN eval), A6 (aerial flips). Exemplar-free.
FULL = ['strong_base_teacher', 'full_base', 'precise_pseudo',
        'old_score_protect', 'teacher_bn_eval', 'aerial_flip']


def _v2(dataset, settings, extra=(), reuse=None, joint_ref=None, gpus=2,
        ours=True):
    imp = dict(OURS) if ours else {}
    # E0 in every V2 run (also the baselines): same distillation balance on
    # 1 and 2 GPUs; a no-op on 2 GPUs
    imp['kd_gpu_norm'] = True
    imp.update({k: True for k in extra})
    return dict(dataset=dataset, settings=list(settings), improve=imp,
                joint_ref=joint_ref, reuse_from=reuse, gpus=gpus)


EXPERIMENTS.update({
    # ---- Job B (2 GPUs): DIOR-IOD joint + 10+10 --------------------------
    'dior_joint': _v2('dior_iod', ['dior_joint']),
    'dior_10_10_A1A2': _v2('dior_iod', ['dior_10_10'],
                           joint_ref='dior_joint'),
    'dior_10_10_A1A2_C2C3': _v2('dior_iod', ['dior_10_10'],
                                ['precise_pseudo', 'old_score_protect'],
                                reuse='dior_10_10_A1A2',
                                joint_ref='dior_joint'),
    # D1 (stronger base + teacher) with C2 + C3: the candidate for the SOTA
    # comparison (decided 26 Nov); reuses the CPR step of the A1+A2 run
    'dior_10_10_A1A2_D1_C2C3': _v2('dior_iod', ['dior_10_10'],
                                   ['strong_base_teacher', 'precise_pseudo',
                                    'old_score_protect'],
                                   reuse='dior_10_10_A1A2',
                                   joint_ref='dior_joint'),
    # end of Job A (only if time remains): the YOLO-IOD baseline, all OFF
    'dior_10_10_baseline': _v2('dior_iod', ['dior_10_10'], ours=False,
                               joint_ref='dior_joint'),
    # ---- Job C (1 GPU): every DIOR-IOD 5+5+5+5 run (same GPU count) ------
    'dior_5x4_A1A2': _v2('dior_iod', ['dior_5x4'], joint_ref='dior_joint',
                         gpus=1),
    'dior_5x4_A1A2_C2C3': _v2('dior_iod', ['dior_5x4'],
                              ['precise_pseudo', 'old_score_protect'],
                              reuse='dior_5x4_A1A2', joint_ref='dior_joint',
                              gpus=1),
    'dior_5x4_baseline': _v2('dior_iod', ['dior_5x4'], ours=False,
                             joint_ref='dior_joint', gpus=1),
    # ---- Job A (2 GPUs): AI-TOD forgetting fixes on A1 + A2 --------------
    # (AI-TOD joint: 26.9 AP, BTPYOLOAITOD aitod_baseline, all OFF)
    'aitod2_A1A2': _v2('aitod', ['c4_4', 'c2_2_2_2']),
    'aitod2_A1A2_C1': _v2('aitod', ['c4_4', 'c2_2_2_2'], ['replay'],
                          reuse='aitod2_A1A2'),
    # C2 alone; runs after C2 + C3 and reuses its pseudo-labels
    'aitod2_A1A2_C2': _v2('aitod', ['c4_4', 'c2_2_2_2'], ['precise_pseudo'],
                          reuse='aitod2_A1A2_C2C3'),
    'aitod2_A1A2_C2C3': _v2('aitod', ['c4_4', 'c2_2_2_2'],
                            ['precise_pseudo', 'old_score_protect'],
                            reuse='aitod2_A1A2'),
    # D1 alone on top of A1 + A2 (new base and teacher; CPR reused)
    'aitod2_A1A2_D1': _v2('aitod', ['c4_4', 'c2_2_2_2'],
                          ['strong_base_teacher'], reuse='aitod2_A1A2'),
    # C4 = evaluation only: every training is reused from its reference
    'aitod2_A1A2_C2C3_C4': _v2('aitod', ['c4_4', 'c2_2_2_2'],
                               ['precise_pseudo', 'old_score_protect',
                                'weight_interp'], reuse='aitod2_A1A2_C2C3'),
    'aitod2_A1A2_C1_C4': _v2('aitod', ['c4_4', 'c2_2_2_2'],
                             ['replay', 'weight_interp'],
                             reuse='aitod2_A1A2_C1'),
})

# ---- 26 Nov: headline runs (FULL = D1 D2 C2 C3 E1 A6, plus E0 and A1 A2) --
# Each runs FIRST in its job. FULL is exemplar-free; FULL_C1 adds the
# declared replay variant. reuse: only provably identical steps are taken
# (in practice the CPR step, which no FULL switch changes).
EXPERIMENTS.update({
    'dior_10_10_FULL': _v2('dior_iod', ['dior_10_10'], FULL,
                           joint_ref='dior_joint'),
    'dior_5x4_FULL': _v2('dior_iod', ['dior_5x4'], FULL,
                         joint_ref='dior_joint', gpus=1),
    'aitod2_FULL': _v2('aitod', ['c4_4', 'c2_2_2_2'], FULL,
                       reuse='aitod2_A1A2'),
    'aitod2_FULL_C1': _v2('aitod', ['c4_4', 'c2_2_2_2'], FULL + ['replay'],
                          reuse='aitod2_FULL'),
    # C4 = evaluation only on the FULL models (alpha 0.2 and 0.4 reported)
    'aitod2_FULL_C4': _v2('aitod', ['c4_4', 'c2_2_2_2'],
                          FULL + ['weight_interp'], reuse='aitod2_FULL'),
    # ablation of the stronger base + teacher alone (only if time remains)
    'aitod2_A1A2_D1D2': _v2('aitod', ['c4_4', 'c2_2_2_2'],
                            ['strong_base_teacher', 'full_base'],
                            reuse='aitod2_A1A2'),
})
# The single-switch references reuse the CPR step of the FULL run before
# them (same job, finished earlier)
EXPERIMENTS['dior_10_10_A1A2']['reuse_from'] = 'dior_10_10_FULL'
EXPERIMENTS['dior_5x4_A1A2']['reuse_from'] = 'dior_5x4_FULL'

# Where B2 (adaptive_iks) takes its calibration from, per dataset: the
# importance files of an all-OFF run on the same dataset.
IKS_CALIBRATION_SOURCE = {
    'aitod': dict(work=osp.join(V1_PROJECT_ROOT, 'outputs', 'main', 'work'),
                  settings=['c4_4', 'c7_1', 'c2_2_2_2'],
                  out=osp.join(SHARED_DIR, 'iks_calibration_aitod.json')),
    'aitod_test': dict(work=osp.join(V1_PROJECT_ROOT, 'outputs', 'main',
                                     'work'),
                       settings=['c4_4', 'c7_1', 'c2_2_2_2'],
                       out=osp.join(SHARED_DIR,
                                    'iks_calibration_aitod.json')),
    'coco': dict(work=osp.join(OUTPUTS_DIR, 'coco_yoloiod_40_40', 'work'),
                 settings=['coco_40_40'],
                 out=osp.join(SHARED_DIR, 'iks_calibration_coco.json')),
}
DEFAULT_EXPERIMENT = 'aitod_baseline'
QUICK_CHECK_SETTINGS = list(SMOKE_ORDER)
QUICK_CHECK_SETTINGS_COCO = ['coco_joint', 'coco_40_40', 'coco_20x4']
QUICK_CHECK_SETTINGS_DIOR = list(SMOKE_ORDER_DIOR)


# --------------------------------------------------------------------------
# Experiment groups: several experiments in ONE sbatch job, run one after
# another (no queue wait between them).
#   bash run/submit.sh aitod_ablations
# Order: the baseline first (the others reuse its finished steps), then the
# short ablations, so their results arrive early.
# --------------------------------------------------------------------------
EXPERIMENT_GROUPS = {
    'aitod_ablations': [
        'aitod_baseline',
        'aitod_B1_adaptive_pseudo', 'aitod_B3_scale_kd',
        'aitod_A4_aerial_vocab', 'aitod_A3_nwd', 'aitod_A3b_tiny_assign',
        'aitod_A5_p2_head',
        'aitod_A1_stage_warmup', 'aitod_B2_adaptive_iks', 'aitod_A2_rfs',
        'aitod_all_on',
    ],
    # ---- V2 jobs (plan BTP_PLAN_TRACKAB_24NOV.md), in order of value -----
    # Job B, 2 GPUs, submitted FIRST: the joint run decides whether the
    # STAR-IOD numbers are reachable
    # (26 Nov: the headline FULL run comes right after joint / the A1+A2
    #  reference, so a late queue still yields the headline number)
    'dior_jobB': ['dior_joint', 'dior_10_10_FULL', 'dior_10_10_A1A2',
                  'dior_10_10_A1A2_C2C3'],
    # Job A, 2 GPUs (waits behind Job B: QOS 3 GPUs per user)
    # (26 Nov: dropped aitod2_A1A2_C2 (C2 alone) and aitod2_A1A2_C1_C4;
    #  aitod2_A1A2_D1 became the D1+D2 ablation at the end)
    'aitod_jobA': ['aitod2_A1A2', 'aitod2_FULL', 'aitod2_FULL_C1',
                   'aitod2_A1A2_C1', 'aitod2_A1A2_C2C3', 'aitod2_FULL_C4',
                   'dior_10_10_baseline', 'aitod2_A1A2_D1D2'],
    # Job C, 1 GPU, runs beside the 2-GPU job
    'dior_jobC': ['dior_5x4_FULL', 'dior_5x4_A1A2', 'dior_5x4_baseline',
                  'dior_5x4_A1A2_C2C3'],
}


def expand_experiments(names):
    """Experiment and group names -> list of experiment names (in order,
    without repeats). Unknown names stop with the list of known ones."""
    out = []
    for n in names:
        members = EXPERIMENT_GROUPS.get(n, [n])
        for m in members:
            if m not in EXPERIMENTS:
                raise SystemExit(
                    f'unknown experiment or group {m!r}. Groups: '
                    + ', '.join(sorted(EXPERIMENT_GROUPS))
                    + '. Experiments: ' + ', '.join(sorted(EXPERIMENTS)))
            if m not in out:
                out.append(m)
    return out


def experiment_gpus(name):
    """GPU count an experiment must run on (V2; default 2)."""
    return int(EXPERIMENTS[name].get('gpus', 2))


def get_experiment(name):
    if name not in EXPERIMENTS:
        raise SystemExit(f'unknown experiment {name!r}. Known experiments: '
                         + ', '.join(sorted(EXPERIMENTS)))
    exp = dict(EXPERIMENTS[name])
    if exp['improve'] == 'BEST_AITOD':
        if not BEST_AITOD_SWITCHES:
            raise SystemExit(
                f'experiment {name} uses BEST_AITOD_SWITCHES, which is still '
                'empty: fill it in in aitod/common.py after the ablations')
        exp['improve'] = {k: True for k in BEST_AITOD_SWITCHES}
    elif exp['improve'] == 'BEST_COCO':
        exp['improve'] = {k: True for k in BEST_COCO_SWITCHES}
    exp.setdefault('hp_override', {})
    kind = DATASETS[exp['dataset']]['settings_of']
    for s in exp['settings']:
        assert s in SETTINGS and SETTINGS[s]['dataset'] == kind, (name, s)
    return exp


def apply_gpu_mem_cap():
    """Smoke test and direct run only: limit this process to
    AITOD_GPU_MEM_GB of GPU memory (PyTorch raises a normal CUDA
    out-of-memory error instead of using more). Not set in the sbatch run
    -> no effect there."""
    gb = os.environ.get('AITOD_GPU_MEM_GB')
    if not gb:
        return
    import torch
    if not torch.cuda.is_available():
        return
    dev = int(os.environ.get('LOCAL_RANK', 0))
    total = torch.cuda.get_device_properties(dev).total_memory
    frac = min(1.0, float(gb) * 1024 ** 3 / total)
    torch.cuda.set_per_process_memory_fraction(frac, device=dev)
    print(f'[AITOD] GPU memory of this process capped at '
          f'{float(gb):.0f} GB (fraction {frac:.3f} of GPU {dev})', flush=True)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def log(msg, err=False):
    line = f'[{now()}] {msg}'
    print(line, flush=True)
    if err:
        print(line, file=sys.stderr, flush=True)


def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def atomic_write_json(obj, path, indent=None):
    os.makedirs(osp.dirname(osp.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)


def atomic_write_text(text, path):
    os.makedirs(osp.dirname(osp.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='\n') as f:
        f.write(text)
    os.replace(tmp, path)


def is_valid_torch_file(path):
    """Cheap integrity check of a torch.save file (zip format).

    A file truncated by a killed job has no valid zip central directory, so
    opening it fails. This avoids loading multi-GB checkpoints just to check
    them.
    """
    if not osp.isfile(path) or osp.getsize(path) == 0:
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            return len(zf.namelist()) > 0
    except Exception:
        pass
    # Older torch.save format (not a zip, starts with a pickle header), e.g.
    # the pre-trained YOLO-World checkpoint. Our own checkpoints always use
    # the zip format, so truncation detection for them is unaffected.
    try:
        with open(path, 'rb') as f:
            head = f.read(2)
        return head[:1] == b'\x80' and osp.getsize(path) > 1024 * 1024
    except Exception:
        return False


def setting_groups(order, sizes):
    groups, k = [], 0
    for s in sizes:
        groups.append(list(order[k:k + s]))
        k += s
    assert k == len(order), (order, sizes)
    return groups
