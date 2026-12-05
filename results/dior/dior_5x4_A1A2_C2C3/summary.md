# dior_5x4_A1A2_C2C3 on DIOR-IOD, STAR-IOD protocol (train -> test) - results

GPUs: **1** (runs are only compared with runs on the same GPU count)

Improvements ON: **A1+A2+C2+C3+E0**

All AP values in % (COCO protocol, maxDets=100). AP_s/m/l = small (<32^2 px^2) / medium / large (>96^2). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_s | AP_m | AP_l | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dior_5x4 | STAR-IOD DIOR-IOD 5+5+5+5 | 46.8 | 62.9 | 51.3 | 14.2 | 37.3 | 64.2 | 48.9 | 40.4 | - | - | - |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| dior_5x4 | 0 | airplane+airport+bridge+expressway service area+expressway toll station | 42.5 | 58.4 | 42.5 | 42.5 |
| dior_5x4 | 1 | airplane+airport+bridge+expressway service area+expressway toll station+baseball field+basketball court+golf course+chimney+dam | 51.3 | 65.9 | 37.8 | 64.9 |
| dior_5x4 | 2 | airplane+airport+bridge+expressway service area+expressway toll station+baseball field+basketball court+golf course+chimney+dam+ground track field+stadium+storage tank+tennis court+windmill | 51.7 | 67.9 | 33.4 | 61.3 |
| dior_5x4 | 3 | airplane+airport+bridge+expressway service area+expressway toll station+baseball field+basketball court+golf course+chimney+dam+ground track field+stadium+storage tank+tennis court+windmill+harbor+overpass+ship+train station+vehicle | 46.8 | 62.9 | 31.7 | 40.4 |

(per-class AP of the final models: results/per_class.csv)

## LoCo vs conventional split (CoGap)

_no results yet_
