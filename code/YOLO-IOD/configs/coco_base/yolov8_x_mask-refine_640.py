# Base config for YOLO-IOD on MS COCO (BTPYOLOAITOD).
#
# The released YOLO-IOD COCO configs use
# yolov8_x_mask-refine_syncbn_fast_8xb16-500e_coco.py directly. This file is
# the same base, written in the same form as configs/aitod_base so the
# generated configs can use either: img_scale 640 x 640 and max_per_img 300
# are the released values, and the pipelines below are the base pipelines
# rebuilt with exactly the same transforms.
_base_ = ('../../third_party/mmyolo/configs/yolov8/'
          'yolov8_x_mask-refine_syncbn_fast_8xb16-500e_coco.py')

img_scale = (640, 640)  # width, height (released YOLO-IOD COCO value)
affine_scale = _base_.affine_scale
pre_transform = _base_.pre_transform
last_transform = _base_.last_transform
min_area_ratio = _base_.min_area_ratio
use_mask2refine = _base_.use_mask2refine
max_aspect_ratio = _base_.max_aspect_ratio
copypaste_prob = _base_.copypaste_prob
mixup_prob = _base_.mixup_prob

model = dict(test_cfg=dict(max_per_img=300))   # released value

mosaic_affine_transform = [
    dict(
        type='Mosaic',
        img_scale=img_scale,
        pad_val=114.0,
        pre_transform=pre_transform),
    dict(type='YOLOv5CopyPaste', prob=copypaste_prob),
    dict(
        type='YOLOv5RandomAffine',
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        max_aspect_ratio=100.,
        scaling_ratio_range=(1 - affine_scale, 1 + affine_scale),
        border=(-img_scale[0] // 2, -img_scale[1] // 2),
        border_val=(114, 114, 114),
        min_area_ratio=min_area_ratio,
        use_mask_refine=use_mask2refine)
]

train_pipeline = [
    *pre_transform, *mosaic_affine_transform,
    dict(
        type='YOLOv5MixUp',
        prob=mixup_prob,
        pre_transform=[*pre_transform, *mosaic_affine_transform]),
    *last_transform
]

train_pipeline_stage2 = [
    *pre_transform,
    dict(type='YOLOv5KeepRatioResize', scale=img_scale),
    dict(
        type='LetterResize',
        scale=img_scale,
        allow_scale_up=True,
        pad_val=dict(img=114.0)),
    dict(
        type='YOLOv5RandomAffine',
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        scaling_ratio_range=(1 - affine_scale, 1 + affine_scale),
        max_aspect_ratio=max_aspect_ratio,
        border_val=(114, 114, 114),
        min_area_ratio=min_area_ratio,
        use_mask_refine=use_mask2refine), *last_transform
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='YOLOv5KeepRatioResize', scale=img_scale),
    dict(
        type='LetterResize',
        scale=img_scale,
        allow_scale_up=False,
        pad_val=dict(img=114)),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param'))
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))
