# aitod2_A1A2 on AI-TOD-v2 (train -> val) - results

GPUs: **2** (runs are only compared with runs on the same GPU count)

Improvements ON: **A1+A2+E0**

All AP values in % (AI-TOD protocol, maxDets=1500). AP_vt/t/s/m = very tiny (<8px) / tiny (8-16) / small (16-32) / medium (>32). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c4_4 | 40+40 | 18.7 | 40.4 | 14.5 | 3.8 | 16.2 | 29.7 | 44.0 | 19.9 | 17.4 | - | - | - |
| c2_2_2_2 | 20-20 | 16.8 | 36.0 | 13.0 | 3.2 | 14.6 | 26.4 | 41.7 | 20.5 | 5.4 | - | - | - |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| c4_4 | 0 | airplane+bridge+storage tank+ship | 29.5 | 59.1 | 29.5 | 29.5 |
| c4_4 | 1 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 18.7 | 40.4 | 19.9 | 17.4 |
| c2_2_2_2 | 0 | airplane+bridge | 12.0 | 27.4 | 12.0 | 12.0 |
| c2_2_2_2 | 1 | airplane+bridge+storage tank+ship | 24.7 | 47.4 | 9.1 | 40.4 |
| c2_2_2_2 | 2 | airplane+bridge+storage tank+ship+swimming pool+vehicle | 22.2 | 46.2 | 6.2 | 27.9 |
| c2_2_2_2 | 3 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 16.8 | 36.0 | 4.3 | 5.4 |

## Per-class AP of the final models

| setting | airplane | bridge | storage tank | ship | swimming pool | vehicle | person | windmill |
|---|---|---|---|---|---|---|---|---|
| c4_4 | 19.2 | 0.3 | 33.4 | 26.8 | 27.1 | 30.6 | 10.4 | 1.5 |
| c2_2_2_2 | 8.7 | 0.0 | 36.9 | 25.1 | 24.8 | 27.8 | 8.8 | 2.0 |

## LoCo vs conventional split (CoGap)

_no results yet_
