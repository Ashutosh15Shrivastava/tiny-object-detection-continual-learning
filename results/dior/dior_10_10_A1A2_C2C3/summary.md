# dior_10_10_A1A2_C2C3 on DIOR-IOD, STAR-IOD protocol (train -> test) - results

GPUs: **2** (runs are only compared with runs on the same GPU count)

Improvements ON: **A1+A2+C2+C3+E0**

All AP values in % (COCO protocol, maxDets=100). AP_s/m/l = small (<32^2 px^2) / medium / large (>96^2). AbsGap / RelGap = gap to joint training. Joint AP taken from experiment `dior_joint`.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_s | AP_m | AP_l | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dior_10_10 | STAR-IOD DIOR-IOD 10+10 | 50.9 | 68.2 | 56.0 | 16.4 | 42.7 | 67.8 | 37.4 | 64.5 | 61.5 | 10.6 | 17.23 |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| dior_10_10 | 0 | airplane+airport+bridge+expressway service area+expressway toll station+harbor+overpass+ship+train station+vehicle | 39.3 | 57.5 | 39.3 | 39.3 |
| dior_10_10 | 1 | airplane+airport+bridge+expressway service area+expressway toll station+harbor+overpass+ship+train station+vehicle+baseball field+basketball court+chimney+dam+golf course+ground track field+stadium+storage tank+tennis court+windmill | 50.9 | 68.2 | 37.4 | 64.5 |

(per-class AP of the final models: results/per_class.csv)

## LoCo vs conventional split (CoGap)

_no results yet_
