# aitod2_A1A2_C1 on AI-TOD-v2 (train -> val) - results

GPUs: **2** (runs are only compared with runs on the same GPU count)

Improvements ON: **A1+A2+C1+E0**

All AP values in % (AI-TOD protocol, maxDets=1500). AP_vt/t/s/m = very tiny (<8px) / tiny (8-16) / small (16-32) / medium (>32). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c4_4 | 40+40 | 22.5 | 48.7 | 17.1 | 5.1 | 20.6 | 32.9 | 46.4 | 27.2 | 17.7 | - | - | - |
| c2_2_2_2 | 20-20 | 21.0 | 46.4 | 15.8 | 4.5 | 19.3 | 31.2 | 45.2 | 26.0 | 5.8 | - | - | - |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| c4_4 | 0 | airplane+bridge+storage tank+ship | 29.5 | 59.1 | 29.5 | 29.5 |
| c4_4 | 1 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 22.5 | 48.7 | 27.2 | 17.7 |
| c2_2_2_2 | 0 | airplane+bridge | 12.0 | 27.4 | 12.0 | 12.0 |
| c2_2_2_2 | 1 | airplane+bridge+storage tank+ship | 27.2 | 53.7 | 14.3 | 40.0 |
| c2_2_2_2 | 2 | airplane+bridge+storage tank+ship+swimming pool+vehicle | 26.3 | 55.7 | 14.1 | 29.0 |
| c2_2_2_2 | 3 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 21.0 | 46.4 | 15.1 | 5.8 |

## Per-class AP of the final models

| setting | airplane | bridge | storage tank | ship | swimming pool | vehicle | person | windmill |
|---|---|---|---|---|---|---|---|---|
| c4_4 | 26.4 | 11.2 | 41.1 | 30.1 | 28.4 | 30.6 | 10.5 | 1.4 |
| c2_2_2_2 | 23.4 | 6.9 | 41.8 | 29.2 | 25.9 | 29.1 | 9.5 | 2.0 |

## LoCo vs conventional split (CoGap)

_no results yet_
