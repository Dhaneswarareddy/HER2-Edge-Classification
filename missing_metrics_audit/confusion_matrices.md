# Confusion matrices — audit batch 1
Rows = actual classes; columns = predicted classes. Class order: [0, 1+, 2+, 3+].

## frozen_linear — val (n=727)

| Actual \ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 12 | 8 | 13 | 3 |
| **1+** | 1 | 99 | 63 | 9 |
| **2+** | 6 | 30 | 261 | 24 |
| **3+** | 0 | 13 | 46 | 139 |


## frozen_linear — test (n=758)

| Actual \ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 14 | 5 | 16 | 1 |
| **1+** | 1 | 89 | 71 | 12 |
| **2+** | 3 | 28 | 270 | 22 |
| **3+** | 0 | 10 | 34 | 182 |


## frozen_mlp — val (n=727)

| Actual \ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 16 | 13 | 7 | 0 |
| **1+** | 0 | 135 | 32 | 5 |
| **2+** | 9 | 52 | 240 | 20 |
| **3+** | 0 | 36 | 32 | 130 |


## frozen_mlp — test (n=758)

| Actual \ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 16 | 7 | 13 | 0 |
| **1+** | 4 | 114 | 52 | 3 |
| **2+** | 5 | 70 | 231 | 17 |
| **3+** | 1 | 31 | 25 | 169 |


## partial — val (n=727)

| Actual \ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 26 | 1 | 5 | 4 |
| **1+** | 1 | 145 | 12 | 14 |
| **2+** | 2 | 19 | 284 | 16 |
| **3+** | 0 | 7 | 23 | 168 |


## partial — test (n=758)

| Actual \ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 24 | 4 | 6 | 2 |
| **1+** | 0 | 150 | 17 | 6 |
| **2+** | 0 | 18 | 300 | 5 |
| **3+** | 2 | 5 | 12 | 207 |


## DenseNet121__ce__hires — val (n=727)

| Actual \ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 31 | 2 | 1 | 2 |
| **1+** | 2 | 152 | 6 | 12 |
| **2+** | 0 | 12 | 305 | 4 |
| **3+** | 0 | 9 | 9 | 180 |


## DenseNet121__ce__hires — test (n=758)

| Actual \ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 34 | 1 | 1 | 0 |
| **1+** | 5 | 159 | 8 | 1 |
| **2+** | 1 | 3 | 317 | 2 |
| **3+** | 0 | 5 | 5 | 216 |


## DenseNet121__ce__lowbatch — val (n=727)

| Actual \ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 33 | 1 | 1 | 1 |
| **1+** | 1 | 144 | 12 | 15 |
| **2+** | 2 | 12 | 304 | 3 |
| **3+** | 0 | 13 | 17 | 168 |


## DenseNet121__ce__lowbatch — test (n=758)

| Actual \ Predicted | 0 | 1+ | 2+ | 3+ |
|---|---:|---:|---:|---:|
| **0** | 32 | 3 | 0 | 1 |
| **1+** | 5 | 157 | 7 | 4 |
| **2+** | 4 | 7 | 310 | 2 |
| **3+** | 0 | 5 | 8 | 213 |

---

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


---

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


---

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


---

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


---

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

