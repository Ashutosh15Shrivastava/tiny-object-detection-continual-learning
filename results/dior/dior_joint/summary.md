# dior_joint on DIOR-IOD, STAR-IOD protocol (train -> test) - results

GPUs: **2** (runs are only compared with runs on the same GPU count)

Improvements ON: **A1+A2+E0**

All AP values in % (COCO protocol, maxDets=100). AP_s/m/l = small (<32^2 px^2) / medium / large (>96^2). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_s | AP_m | AP_l | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dior_joint | DIOR joint training (upper bound) | 61.5 | 81.8 | 67.3 | 24.3 | 52.8 | 79.6 | - | - | - | - | - |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| dior_joint | 0 | airplane+airport+bridge+expressway service area+expressway toll station+harbor+overpass+ship+train station+vehicle+baseball field+basketball court+chimney+dam+golf course+ground track field+stadium+storage tank+tennis court+windmill | 61.5 | 81.8 | 61.5 | 61.5 |

(per-class AP of the final models: results/per_class.csv)

## LoCo vs conventional split (CoGap)

_no results yet_
