# Confusion matrices — audit batch 3

Rows = actual classes; columns = predicted classes. Class order: [0, 1+, 2+, 3+].
## ConvNeXtTiny__ce — val (n=727; diagonal accuracy 0.90233838; reported 0.90233838)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 29 | 2 | 4 | 1 |
| **1+** | 0 | 146 | 14 | 12 |
| **2+** | 1 | 5 | 308 | 7 |
| **3+** | 0 | 8 | 17 | 173 |

## ConvNeXtTiny__ce — test (n=758; diagonal accuracy 0.92612137; reported 0.92612137)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 28 | 2 | 3 | 3 |
| **1+** | 0 | 154 | 16 | 3 |
| **2+** | 0 | 15 | 305 | 3 |
| **3+** | 0 | 3 | 8 | 215 |

## EfficientNetB0__ce — val (n=727; diagonal accuracy 0.89133425; reported 0.89133425)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 32 | 1 | 2 | 1 |
| **1+** | 1 | 152 | 7 | 12 |
| **2+** | 0 | 14 | 295 | 12 |
| **3+** | 0 | 9 | 20 | 169 |

## EfficientNetB0__ce — test (n=758; diagonal accuracy 0.93271768; reported 0.93271768)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 31 | 1 | 3 | 1 |
| **1+** | 0 | 156 | 13 | 4 |
| **2+** | 0 | 11 | 308 | 4 |
| **3+** | 0 | 8 | 6 | 212 |

## MobileNetV3Small__ce — val (n=727; diagonal accuracy 0.85419532; reported 0.85419532)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 27 | 4 | 2 | 3 |
| **1+** | 1 | 133 | 23 | 15 |
| **2+** | 3 | 20 | 292 | 6 |
| **3+** | 1 | 13 | 15 | 169 |

## MobileNetV3Small__ce — test (n=758; diagonal accuracy 0.91292876; reported 0.91292876)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 29 | 3 | 2 | 2 |
| **1+** | 1 | 152 | 16 | 4 |
| **2+** | 2 | 17 | 301 | 3 |
| **3+** | 1 | 2 | 13 | 210 |

## MobileNetV3Large__ce — val (n=727; diagonal accuracy 0.87070151; reported 0.87070151)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 33 | 0 | 2 | 1 |
| **1+** | 2 | 121 | 25 | 24 |
| **2+** | 4 | 11 | 300 | 6 |
| **3+** | 1 | 1 | 17 | 179 |

## MobileNetV3Large__ce — test (n=758; diagonal accuracy 0.90765172; reported 0.90765172)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 30 | 2 | 4 | 0 |
| **1+** | 5 | 144 | 20 | 4 |
| **2+** | 4 | 9 | 305 | 5 |
| **3+** | 1 | 6 | 10 | 209 |

## MobileNetV3Large__corn — val (n=727; diagonal accuracy 0.89408528; reported 0.89408528)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 31 | 0 | 4 | 1 |
| **1+** | 1 | 137 | 12 | 22 |
| **2+** | 2 | 9 | 305 | 5 |
| **3+** | 0 | 2 | 19 | 177 |

## MobileNetV3Large__corn — test (n=758; diagonal accuracy 0.93667546; reported 0.93667546)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 31 | 1 | 3 | 1 |
| **1+** | 2 | 158 | 11 | 2 |
| **2+** | 2 | 11 | 303 | 7 |
| **3+** | 0 | 2 | 6 | 218 |

