# Confusion matrices — audit batch 5

Rows = actual classes; columns = predicted classes. Class order: [0, 1+, 2+, 3+].
## DenseNet121__corn — val (n=727; diagonal accuracy 0.88033012; reported 0.88033012)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 32 | 0 | 3 | 1 |
| **1+** | 1 | 130 | 27 | 14 |
| **2+** | 0 | 8 | 308 | 5 |
| **3+** | 0 | 3 | 25 | 170 |

## DenseNet121__corn — test (n=758; diagonal accuracy 0.91424802; reported 0.91424802)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 31 | 1 | 2 | 2 |
| **1+** | 2 | 145 | 20 | 6 |
| **2+** | 1 | 6 | 311 | 5 |
| **3+** | 1 | 6 | 13 | 206 |

## EfficientNetV2B0__ce__init_fyp2 — val (n=727; diagonal accuracy 0.90233838; reported 0.90233838)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 30 | 2 | 2 | 2 |
| **1+** | 4 | 148 | 11 | 9 |
| **2+** | 0 | 14 | 302 | 5 |
| **3+** | 0 | 9 | 13 | 176 |

## EfficientNetV2B0__ce__init_fyp2 — test (n=758; diagonal accuracy 0.91952507; reported 0.91952507)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 33 | 1 | 0 | 2 |
| **1+** | 3 | 155 | 9 | 6 |
| **2+** | 2 | 16 | 292 | 13 |
| **3+** | 1 | 3 | 5 | 217 |

## EfficientNetV2B0__ce__lowbatch — val (n=727; diagonal accuracy 0.86795048; reported 0.86795048)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 32 | 4 | 0 | 0 |
| **1+** | 1 | 152 | 13 | 6 |
| **2+** | 3 | 28 | 288 | 2 |
| **3+** | 1 | 14 | 24 | 159 |

## EfficientNetV2B0__ce__lowbatch — test (n=758; diagonal accuracy 0.90501319; reported 0.90501319)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 32 | 3 | 1 | 0 |
| **1+** | 3 | 154 | 13 | 3 |
| **2+** | 1 | 29 | 291 | 2 |
| **3+** | 0 | 9 | 8 | 209 |

## EfficientNetV2B0__ce__mix_fyp2 — val (n=727; diagonal accuracy 0.88445667; reported 0.88445667)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 31 | 3 | 0 | 2 |
| **1+** | 1 | 151 | 10 | 10 |
| **2+** | 2 | 20 | 290 | 9 |
| **3+** | 1 | 4 | 22 | 171 |

## EfficientNetV2B0__ce__mix_fyp2 — test (n=758; diagonal accuracy 0.91688654; reported 0.91688654)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 33 | 1 | 2 | 0 |
| **1+** | 2 | 153 | 16 | 2 |
| **2+** | 1 | 12 | 297 | 13 |
| **3+** | 1 | 4 | 9 | 212 |

## EfficientNetV2B0__corn — val (n=727; diagonal accuracy 0.86244842; reported 0.86244842)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 30 | 2 | 3 | 1 |
| **1+** | 2 | 140 | 23 | 7 |
| **2+** | 0 | 19 | 294 | 8 |
| **3+** | 1 | 7 | 27 | 163 |

## EfficientNetV2B0__corn — test (n=758; diagonal accuracy 0.90633245; reported 0.90633245)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 32 | 3 | 1 | 0 |
| **1+** | 4 | 151 | 15 | 3 |
| **2+** | 1 | 16 | 296 | 10 |
| **3+** | 1 | 8 | 9 | 208 |

