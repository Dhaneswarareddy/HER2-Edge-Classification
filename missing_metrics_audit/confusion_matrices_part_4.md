# Confusion matrices — audit batch 4

Rows = actual classes; columns = predicted classes. Class order: [0, 1+, 2+, 3+].
## MobileNetV3Small__ce__cw — val (n=727; diagonal accuracy 0.85419532; reported 0.85419532)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 29 | 4 | 1 | 2 |
| **1+** | 2 | 145 | 15 | 10 |
| **2+** | 7 | 24 | 282 | 8 |
| **3+** | 1 | 12 | 20 | 165 |

## MobileNetV3Small__ce__cw — test (n=758; diagonal accuracy 0.90633245; reported 0.90633245)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 31 | 3 | 2 | 0 |
| **1+** | 3 | 153 | 16 | 1 |
| **2+** | 6 | 20 | 292 | 5 |
| **3+** | 2 | 5 | 8 | 211 |

## MobileNetV3Small__ce__hires — val (n=727; diagonal accuracy 0.89821183; reported 0.89821183)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 33 | 2 | 1 | 0 |
| **1+** | 1 | 152 | 11 | 8 |
| **2+** | 4 | 18 | 297 | 2 |
| **3+** | 0 | 8 | 19 | 171 |

## MobileNetV3Small__ce__hires — test (n=758; diagonal accuracy 0.90765172; reported 0.90765172)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 32 | 3 | 0 | 1 |
| **1+** | 3 | 147 | 14 | 9 |
| **2+** | 2 | 18 | 301 | 2 |
| **3+** | 1 | 6 | 11 | 208 |

## MobileNetV3Small__ce__lowbatch — val (n=727; diagonal accuracy 0.85694635; reported 0.85694635)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 29 | 1 | 4 | 2 |
| **1+** | 2 | 123 | 23 | 24 |
| **2+** | 1 | 15 | 297 | 8 |
| **3+** | 1 | 3 | 20 | 174 |

## MobileNetV3Small__ce__lowbatch — test (n=758; diagonal accuracy 0.90501319; reported 0.90501319)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 29 | 1 | 4 | 2 |
| **1+** | 1 | 142 | 25 | 5 |
| **2+** | 4 | 9 | 304 | 6 |
| **3+** | 2 | 3 | 10 | 211 |

## MobileNetV3Small__ce__ls — val (n=727; diagonal accuracy 0.86382393; reported 0.86382393)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 23 | 4 | 3 | 6 |
| **1+** | 1 | 137 | 16 | 18 |
| **2+** | 1 | 19 | 296 | 5 |
| **3+** | 0 | 5 | 21 | 172 |

## MobileNetV3Small__ce__ls — test (n=758; diagonal accuracy 0.90501319; reported 0.90501319)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 27 | 4 | 3 | 2 |
| **1+** | 1 | 149 | 19 | 4 |
| **2+** | 3 | 17 | 298 | 5 |
| **3+** | 1 | 3 | 10 | 212 |

## NASNetMobile__ce — val (n=727; diagonal accuracy 0.88445667; reported 0.88445667)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 28 | 1 | 6 | 1 |
| **1+** | 1 | 141 | 13 | 17 |
| **2+** | 3 | 9 | 303 | 6 |
| **3+** | 0 | 8 | 19 | 171 |

## NASNetMobile__ce — test (n=758; diagonal accuracy 0.92084433; reported 0.92084433)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 30 | 2 | 3 | 1 |
| **1+** | 1 | 149 | 20 | 3 |
| **2+** | 0 | 11 | 308 | 4 |
| **3+** | 0 | 5 | 10 | 211 |

