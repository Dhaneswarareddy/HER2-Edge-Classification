# Confusion matrices — audit batch 6

Rows = actual classes; columns = predicted classes. Class order: [0, 1+, 2+, 3+].
## MobileNetV3Small__ce__hires1024 — val (n=727; diagonal accuracy 0.94085282; reported 0.94085282)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 34 | 1 | 1 | 0 |
| **1+** | 2 | 160 | 2 | 8 |
| **2+** | 0 | 11 | 305 | 5 |
| **3+** | 0 | 10 | 3 | 185 |

## MobileNetV3Small__ce__hires1024 — test (n=758; diagonal accuracy 0.96174142; reported 0.96174142)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 35 | 1 | 0 | 0 |
| **1+** | 2 | 163 | 3 | 5 |
| **2+** | 2 | 11 | 307 | 3 |
| **3+** | 1 | 1 | 0 | 224 |

