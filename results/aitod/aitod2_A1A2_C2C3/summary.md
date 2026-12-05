# aitod2_A1A2_C2C3 on AI-TOD-v2 (train -> val) - results

GPUs: **2** (runs are only compared with runs on the same GPU count)

Improvements ON: **A1+A2+C2+C3+E0**

All AP values in % (AI-TOD protocol, maxDets=1500). AP_vt/t/s/m = very tiny (<8px) / tiny (8-16) / small (16-32) / medium (>32). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c4_4 | 40+40 | 19.2 | 41.6 | 14.8 | 3.8 | 16.5 | 30.2 | 44.9 | 21.0 | 17.3 | - | - | - |
| c2_2_2_2 | 20-20 | 16.7 | 36.4 | 12.8 | 3.2 | 15.1 | 26.1 | 42.3 | 20.5 | 5.5 | - | - | - |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| c4_4 | 0 | airplane+bridge+storage tank+ship | 29.5 | 59.1 | 29.5 | 29.5 |
| c4_4 | 1 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 19.2 | 41.6 | 21.0 | 17.3 |
| c2_2_2_2 | 0 | airplane+bridge | 12.0 | 27.4 | 12.0 | 12.0 |
| c2_2_2_2 | 1 | airplane+bridge+storage tank+ship | 24.9 | 48.3 | 9.6 | 40.2 |
| c2_2_2_2 | 2 | airplane+bridge+storage tank+ship+swimming pool+vehicle | 22.3 | 46.9 | 6.4 | 27.7 |
| c2_2_2_2 | 3 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 16.7 | 36.4 | 5.3 | 5.5 |

## Per-class AP of the final models

| setting | airplane | bridge | storage tank | ship | swimming pool | vehicle | person | windmill |
|---|---|---|---|---|---|---|---|---|
| c4_4 | 19.9 | 2.2 | 33.6 | 28.5 | 26.3 | 30.7 | 10.4 | 1.8 |
| c2_2_2_2 | 10.1 | 0.5 | 37.8 | 25.6 | 20.1 | 28.9 | 9.1 | 1.9 |

## LoCo vs conventional split (CoGap)

_no results yet_
