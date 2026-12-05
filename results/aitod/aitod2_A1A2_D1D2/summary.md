# aitod2_A1A2_D1D2 on AI-TOD-v2 (train -> val) - results

GPUs: **2** (runs are only compared with runs on the same GPU count)

Improvements ON: **A1+A2+D1+D2+E0**

All AP values in % (AI-TOD protocol, maxDets=1500). AP_vt/t/s/m = very tiny (<8px) / tiny (8-16) / small (16-32) / medium (>32). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c4_4 | 40+40 | 21.9 | 46.4 | 17.6 | 4.8 | 19.9 | 33.3 | 47.4 | 25.8 | 17.9 | - | - | - |
| c2_2_2_2 | 20-20 | 17.3 | 36.3 | 14.1 | 3.4 | 15.4 | 27.6 | 43.8 | 21.3 | 5.4 | - | - | - |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| c4_4 | 0 | airplane+bridge+storage tank+ship | 35.0 | 69.7 | 35.0 | 35.0 |
| c4_4 | 1 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 21.9 | 46.4 | 25.8 | 17.9 |
| c2_2_2_2 | 0 | airplane+bridge | 16.7 | 37.3 | 16.7 | 16.7 |
| c2_2_2_2 | 1 | airplane+bridge+storage tank+ship | 26.2 | 51.0 | 12.3 | 40.0 |
| c2_2_2_2 | 2 | airplane+bridge+storage tank+ship+swimming pool+vehicle | 23.7 | 48.4 | 8.1 | 29.5 |
| c2_2_2_2 | 3 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 17.3 | 36.3 | 6.7 | 5.4 |

## Per-class AP of the final models

| setting | airplane | bridge | storage tank | ship | swimming pool | vehicle | person | windmill |
|---|---|---|---|---|---|---|---|---|
| c4_4 | 27.1 | 7.5 | 38.8 | 29.8 | 26.5 | 31.5 | 11.0 | 2.8 |
| c2_2_2_2 | 13.3 | 0.0 | 37.6 | 25.9 | 21.9 | 29.0 | 8.8 | 1.9 |

## LoCo vs conventional split (CoGap)

_no results yet_
