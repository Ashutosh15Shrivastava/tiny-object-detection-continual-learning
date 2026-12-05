# aitod2_FULL_C1 on AI-TOD-v2 (train -> val) - results

GPUs: **2** (runs are only compared with runs on the same GPU count)

Improvements ON: **A1+A2+C1+C2+C3+D1+D2+E0+E1+A6**

All AP values in % (AI-TOD protocol, maxDets=1500). AP_vt/t/s/m = very tiny (<8px) / tiny (8-16) / small (16-32) / medium (>32). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c4_4 | 40+40 | 25.2 | 53.8 | 19.7 | 6.6 | 23.0 | 35.3 | 50.3 | 32.3 | 18.1 | - | - | - |
| c2_2_2_2 | 20-20 | 22.6 | 48.0 | 18.4 | 5.0 | 20.7 | 32.4 | 48.0 | 28.5 | 5.0 | - | - | - |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| c4_4 | 0 | airplane+bridge+storage tank+ship | 35.2 | 69.8 | 35.2 | 35.2 |
| c4_4 | 1 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 25.2 | 53.8 | 32.3 | 18.1 |
| c2_2_2_2 | 0 | airplane+bridge | 18.6 | 41.5 | 18.6 | 18.6 |
| c2_2_2_2 | 1 | airplane+bridge+storage tank+ship | 30.1 | 59.0 | 20.5 | 39.7 |
| c2_2_2_2 | 2 | airplane+bridge+storage tank+ship+swimming pool+vehicle | 29.1 | 59.7 | 19.6 | 29.8 |
| c2_2_2_2 | 3 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 22.6 | 48.0 | 19.4 | 5.0 |

## Per-class AP of the final models

| setting | airplane | bridge | storage tank | ship | swimming pool | vehicle | person | windmill |
|---|---|---|---|---|---|---|---|---|
| c4_4 | 34.7 | 18.1 | 44.8 | 31.7 | 30.7 | 30.6 | 9.8 | 1.1 |
| c2_2_2_2 | 25.9 | 13.0 | 43.1 | 30.9 | 28.5 | 29.5 | 8.9 | 1.2 |

## LoCo vs conventional split (CoGap)

_no results yet_
