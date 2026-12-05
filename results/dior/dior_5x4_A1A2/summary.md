# dior_5x4_A1A2 on DIOR-IOD, STAR-IOD protocol (train -> test) - results

GPUs: **1** (runs are only compared with runs on the same GPU count)

Improvements ON: **A1+A2+E0**

All AP values in % (COCO protocol, maxDets=100). AP_s/m/l = small (<32^2 px^2) / medium / large (>96^2). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_s | AP_m | AP_l | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dior_5x4 | STAR-IOD DIOR-IOD 5+5+5+5 | 42.7 | 57.1 | 46.9 | 13.8 | 35.5 | 59.0 | 43.3 | 41.0 | - | - | - |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| dior_5x4 | 0 | airplane+airport+bridge+expressway service area+expressway toll station | 42.5 | 58.4 | 42.5 | 42.5 |
| dior_5x4 | 1 | airplane+airport+bridge+expressway service area+expressway toll station+baseball field+basketball court+golf course+chimney+dam | 48.4 | 62.4 | 31.7 | 65.0 |
| dior_5x4 | 2 | airplane+airport+bridge+expressway service area+expressway toll station+baseball field+basketball court+golf course+chimney+dam+ground track field+stadium+storage tank+tennis court+windmill | 48.0 | 62.9 | 23.1 | 61.9 |
| dior_5x4 | 3 | airplane+airport+bridge+expressway service area+expressway toll station+baseball field+basketball court+golf course+chimney+dam+ground track field+stadium+storage tank+tennis court+windmill+harbor+overpass+ship+train station+vehicle | 42.7 | 57.1 | 19.2 | 41.0 |

(per-class AP of the final models: results/per_class.csv)

## LoCo vs conventional split (CoGap)

_no results yet_
