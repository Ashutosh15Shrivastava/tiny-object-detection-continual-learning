# aitod2_FULL_C4 on AI-TOD-v2 (train -> val) - results

GPUs: **2** (runs are only compared with runs on the same GPU count)

Improvements ON: **A1+A2+C2+C3+C4+D1+D2+E0+E1+A6**

All AP values in % (AI-TOD protocol, maxDets=1500). AP_vt/t/s/m = very tiny (<8px) / tiny (8-16) / small (16-32) / medium (>32). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c4_4 | 40+40 | 22.5 | 48.2 | 17.7 | 5.1 | 19.3 | 33.6 | 49.7 | 26.9 | 18.1 | - | - | - |
| c2_2_2_2 | 20-20 | 18.1 | 38.7 | 14.3 | 4.1 | 16.4 | 27.1 | 45.8 | 22.5 | 4.9 | - | - | - |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| c4_4 | 0 | airplane+bridge+storage tank+ship | 35.2 | 69.8 | 35.2 | 35.2 |
| c4_4 | 1 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 22.5 | 48.2 | 26.9 | 18.1 |
| c2_2_2_2 | 0 | airplane+bridge | 18.6 | 41.5 | 18.6 | 18.6 |
| c2_2_2_2 | 1 | airplane+bridge+storage tank+ship | 27.1 | 54.0 | 14.2 | 40.0 |
| c2_2_2_2 | 2 | airplane+bridge+storage tank+ship+swimming pool+vehicle | 24.3 | 50.0 | 9.6 | 28.0 |
| c2_2_2_2 | 3 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 18.1 | 38.7 | 7.9 | 4.9 |

## Per-class AP of the final models

| setting | airplane | bridge | storage tank | ship | swimming pool | vehicle | person | windmill |
|---|---|---|---|---|---|---|---|---|
| c4_4 | 28.8 | 8.7 | 40.1 | 30.1 | 30.4 | 30.8 | 9.8 | 1.6 |
| c2_2_2_2 | 15.0 | 0.7 | 40.1 | 28.8 | 21.4 | 29.0 | 8.2 | 1.5 |

## LoCo vs conventional split (CoGap)

_no results yet_
