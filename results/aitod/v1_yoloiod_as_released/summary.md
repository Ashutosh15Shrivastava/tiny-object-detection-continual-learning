# YOLO-IOD on AI-TOD - results

All AP values in % (AI-TOD protocol, maxDets=1500). AP_vt/t/s/m = very tiny (<8px) / tiny (8-16) / small (16-32) / medium (>32). AbsGap / RelGap = gap to joint training.

## Final model of each setting

| setting | paper_equivalent | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m | AP_old | AP_new | joint_AP | AbsGap | RelGap_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| joint | joint training (upper bound) | 26.5 | 56.6 | 20.3 | 7.6 | 24.1 | 37.2 | 51.3 | - | - | - | - | - |
| c4_4 | 40+40 | 16.6 | 35.8 | 12.9 | 2.9 | 14.2 | 27.6 | 40.6 | 18.1 | 15.0 | 26.5 | 9.9 | 37.50 |
| c7_1 | 70+10 | 15.0 | 31.9 | 11.5 | 2.7 | 12.8 | 25.3 | 40.2 | 16.1 | 7.7 | 26.5 | 11.4 | 43.24 |
| c2_2_2_2 | 20-20 | 14.2 | 30.6 | 10.9 | 2.7 | 13.3 | 22.8 | 36.6 | 17.6 | 3.9 | 26.5 | 12.3 | 46.53 |
| loco4_4 | LoCo 40+40 | 15.0 | 32.5 | 11.6 | 4.9 | 15.5 | 23.3 | 36.0 | 0.8 | 29.3 | 26.5 | 11.4 | 43.24 |
| loco2_2_2_2 | LoCo 20-20 | 10.5 | 23.9 | 7.4 | 2.1 | 9.6 | 19.6 | 29.3 | 7.5 | 19.8 | 26.5 | 15.9 | 60.20 |

## AP after each stage (on all classes learned so far)

| setting | stage | classes_learned | AP | AP50 | AP_base_classes | AP_this_stage_classes |
|---|---|---|---|---|---|---|
| joint | 0 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 26.5 | 56.6 | 26.5 | 26.5 |
| c4_4 | 0 | airplane+bridge+storage tank+ship | 23.8 | 48.5 | 23.7 | 23.7 |
| c4_4 | 1 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 16.6 | 35.8 | 18.1 | 15.0 |
| c7_1 | 0 | airplane+bridge+storage tank+ship+swimming pool+vehicle+windmill | 17.9 | 38.1 | 17.9 | 17.9 |
| c7_1 | 1 | airplane+bridge+storage tank+ship+swimming pool+vehicle+windmill+person | 15.0 | 31.9 | 16.1 | 7.7 |
| c2_2_2_2 | 0 | airplane+bridge | 1.8 | 4.8 | 1.8 | 1.8 |
| c2_2_2_2 | 1 | airplane+bridge+storage tank+ship | 20.1 | 39.2 | 1.5 | 38.7 |
| c2_2_2_2 | 2 | airplane+bridge+storage tank+ship+swimming pool+vehicle | 18.7 | 39.9 | 2.3 | 23.5 |
| c2_2_2_2 | 3 | airplane+bridge+storage tank+ship+swimming pool+vehicle+person+windmill | 14.2 | 30.6 | 1.5 | 3.9 |
| loco4_4 | 0 | airplane+bridge+swimming pool+windmill | 0.8 | 2.0 | 0.8 | 0.8 |
| loco4_4 | 1 | airplane+bridge+swimming pool+windmill+storage tank+ship+vehicle+person | 15.0 | 32.5 | 0.8 | 29.3 |
| loco2_2_2_2 | 0 | airplane+windmill | 2.3 | 5.6 | 2.3 | 2.3 |
| loco2_2_2_2 | 1 | airplane+windmill+bridge+storage tank | 5.3 | 10.5 | 2.6 | 7.9 |
| loco2_2_2_2 | 2 | airplane+windmill+bridge+storage tank+ship+swimming pool | 13.0 | 25.8 | 0.4 | 27.5 |
| loco2_2_2_2 | 3 | airplane+windmill+bridge+storage tank+ship+swimming pool+vehicle+person | 10.5 | 23.9 | 0.1 | 19.8 |

## Per-class AP of the final models

| setting | airplane | bridge | storage tank | ship | swimming pool | vehicle | person | windmill |
|---|---|---|---|---|---|---|---|---|
| joint | 32.2 | 16.8 | 44.8 | 38.4 | 31.4 | 33.5 | 12.6 | 2.1 |
| c4_4 | 16.9 | 0.0 | 29.3 | 26.1 | 19.1 | 29.8 | 10.0 | 1.1 |
| c7_1 | 12.9 | 0.5 | 35.0 | 24.2 | 14.2 | 25.7 | 7.7 | 0.0 |
| c2_2_2_2 | 3.0 | 0.0 | 35.1 | 24.4 | 15.6 | 27.4 | 7.8 | 0.0 |
| loco4_4 | 3.1 | 0.0 | 41.5 | 34.1 | 0.0 | 31.0 | 10.6 | 0.0 |
| loco2_2_2_2 | 0.2 | 0.0 | 14.1 | 21.5 | 9.0 | 29.5 | 10.1 | 0.0 |

## LoCo vs conventional split (CoGap)

| conventional | loco | AP_conventional | AP_loco | CoGap_% |
|---|---|---|---|---|
| c4_4 | loco4_4 | 16.6 | 15.0 | 9.18 |
| c2_2_2_2 | loco2_2_2_2 | 14.2 | 10.5 | 25.56 |
