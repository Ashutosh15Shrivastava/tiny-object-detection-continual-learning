# C4 weight interpolation (final stage; alpha 0 = the normal final model)

theta = alpha x old + (1 - alpha) x new; evaluation only.

| setting | alpha | AP | AP50 | AP_old | AP_new |
|---|---|---|---|---|---|
| c2_2_2_2 | 0.00 | 18.1 | 38.7 | 22.5 | 4.9 |
| c2_2_2_2 | 0.20 | 18.3 | 39.0 | 23.0 | 4.2 |
| c2_2_2_2 | 0.40 | 18.3 | 38.5 | 23.5 | 3.0 |
| c4_4 | 0.00 | 22.5 | 48.2 | 26.9 | 18.1 |
| c4_4 | 0.20 | 23.0 | 48.9 | 29.4 | 16.5 |
| c4_4 | 0.40 | 21.8 | 45.5 | 31.4 | 12.1 |
