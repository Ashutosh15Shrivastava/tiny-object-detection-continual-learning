# dior_5x4_FULL on DIOR-IOD, STAR-IOD protocol (train -> test) - results

GPUs: **1** (runs are only compared with runs on the same GPU count)

Improvements ON: **A1+A2+C2+C3+D1+D2+E0+E1+A6**

All AP values in % (COCO protocol, maxDets=100). AP_s/m/l = small (<32^2 px^2) / medium / large (>96^2). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_s | AP_m | AP_l | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dior_5x4 | STAR-IOD DIOR-IOD 5+5+5+5 | 49.5 | 66.6 | 54.3 | 15.4 | 40.4 | 67.7 | 52.2 | 41.5 | - | - | - |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| dior_5x4 | 0 | airplane+airport+bridge+expressway service area+expressway toll station | 55.2 | 75.6 | 55.2 | 55.2 |
| dior_5x4 | 1 | airplane+airport+bridge+expressway service area+expressway toll station+baseball field+basketball court+golf course+chimney+dam | 56.7 | 73.4 | 47.7 | 65.8 |
| dior_5x4 | 2 | airplane+airport+bridge+expressway service area+expressway toll station+baseball field+basketball court+golf course+chimney+dam+ground track field+stadium+storage tank+tennis court+windmill | 54.7 | 72.2 | 41.8 | 60.8 |
| dior_5x4 | 3 | airplane+airport+bridge+expressway service area+expressway toll station+baseball field+basketball court+golf course+chimney+dam+ground track field+stadium+storage tank+tennis court+windmill+harbor+overpass+ship+train station+vehicle | 49.5 | 66.6 | 40.8 | 41.5 |

(per-class AP of the final models: results/per_class.csv)

## LoCo vs conventional split (CoGap)

_no results yet_
