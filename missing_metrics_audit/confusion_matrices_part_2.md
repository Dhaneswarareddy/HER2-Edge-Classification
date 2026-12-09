# Confusion matrices — audit batch 2

Rows = actual classes; columns = predicted classes. Class order: [0, 1+, 2+, 3+].
## EfficientNetV2B0__ce__hires — val (n=727; accuracy diagonal check 0.95048143 vs reported 0.95048143)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 34 | 0 | 2 | 0 |
| **1+** | 1 | 161 | 6 | 4 |
| **2+** | 0 | 5 | 313 | 3 |
| **3+** | 0 | 4 | 11 | 183 |

## EfficientNetV2B0__ce__hires — test (n=758; accuracy diagonal check 0.97493404 vs reported 0.97493404)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 35 | 0 | 0 | 1 |
| **1+** | 1 | 166 | 3 | 3 |
| **2+** | 1 | 1 | 317 | 4 |
| **3+** | 0 | 2 | 3 | 221 |

## EfficientNetV2B0__ce — val (n=727; accuracy diagonal check 0.89546080 vs reported 0.89546080)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 30 | 2 | 3 | 1 |
| **1+** | 0 | 149 | 14 | 9 |
| **2+** | 1 | 11 | 301 | 8 |
| **3+** | 0 | 2 | 25 | 171 |

## EfficientNetV2B0__ce — test (n=758; accuracy diagonal check 0.92612137 vs reported 0.92612137)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 32 | 2 | 2 | 0 |
| **1+** | 0 | 161 | 10 | 2 |
| **2+** | 1 | 16 | 303 | 3 |
| **3+** | 1 | 4 | 15 | 206 |

## ResNet50__ce — val (n=727; accuracy diagonal check 0.90233838 vs reported 0.90233838)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 30 | 1 | 3 | 2 |
| **1+** | 1 | 147 | 9 | 15 |
| **2+** | 0 | 12 | 301 | 8 |
| **3+** | 1 | 8 | 11 | 178 |

## ResNet50__ce — test (n=758; accuracy diagonal check 0.94854881 vs reported 0.94854881)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 32 | 2 | 1 | 1 |
| **1+** | 2 | 160 | 8 | 3 |
| **2+** | 1 | 8 | 308 | 6 |
| **3+** | 0 | 4 | 3 | 219 |

## DenseNet121__ce — val (n=727; accuracy diagonal check 0.90784044 vs reported 0.90784044)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 31 | 0 | 5 | 0 |
| **1+** | 2 | 152 | 6 | 12 |
| **2+** | 0 | 17 | 298 | 6 |
| **3+** | 0 | 10 | 9 | 179 |

## DenseNet121__ce — test (n=758; accuracy diagonal check 0.94195251 vs reported 0.94195251)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 31 | 1 | 3 | 1 |
| **1+** | 2 | 161 | 6 | 4 |
| **2+** | 1 | 8 | 310 | 4 |
| **3+** | 0 | 7 | 7 | 212 |

## MobileNetV2__ce — val (n=727; accuracy diagonal check 0.85694635 vs reported 0.85694635)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 28 | 2 | 3 | 3 |
| **1+** | 0 | 145 | 12 | 15 |
| **2+** | 2 | 25 | 286 | 8 |
| **3+** | 0 | 9 | 25 | 164 |

## MobileNetV2__ce — test (n=758; accuracy diagonal check 0.93007916 vs reported 0.93007916)

| Actual \\ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 33 | 1 | 2 | 0 |
| **1+** | 0 | 154 | 17 | 2 |
| **2+** | 1 | 13 | 301 | 8 |
| **3+** | 1 | 2 | 6 | 217 |

