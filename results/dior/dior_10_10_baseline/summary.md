# dior_10_10_baseline on DIOR-IOD, STAR-IOD protocol (train -> test) - results

GPUs: **2** (runs are only compared with runs on the same GPU count)

Improvements ON: **E0**

All AP values in % (COCO protocol, maxDets=100). AP_s/m/l = small (<32^2 px^2) / medium / large (>96^2). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_s | AP_m | AP_l | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dior_10_10 | STAR-IOD DIOR-IOD 10+10 | 45.8 | 61.7 | 50.1 | 13.9 | 37.5 | 62.2 | 30.4 | 61.1 | - | - | - |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| dior_10_10 | 0 | airplane+airport+bridge+expressway service area+expressway toll station+harbor+overpass+ship+train station+vehicle | 34.9 | 51.1 | 34.9 | 34.9 |
| dior_10_10 | 1 | airplane+airport+bridge+expressway service area+expressway toll station+harbor+overpass+ship+train station+vehicle+baseball field+basketball court+chimney+dam+golf course+ground track field+stadium+storage tank+tennis court+windmill | 45.8 | 61.7 | 30.4 | 61.1 |

(per-class AP of the final models: results/per_class.csv)

## LoCo vs conventional split (CoGap)

_no results yet_
