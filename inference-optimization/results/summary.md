## 1 concurrent user

| Setup | Output tok/s | vs stock | First token p50, s | First token p95, s | Per token p50, ms | Full answer p95, s | Peak memory, MiB |
|---|---|---|---|---|---|---|---|
| stock | 8.4 (7.9 to 8.4) | 1.00x | 0.43 (0.38 to 0.49) | 0.49 (0.41 to 0.51) | 112 (110 to 120) | 7.7 (6.3 to 7.8) | 3967 |
| final | 14.3 (13.7 to 14.7) | 1.73x | 0.15 (0.15 to 0.16) | 0.17 (0.16 to 0.17) | 67 (65 to 70) | 4.3 (3.6 to 4.6) | 2378 |
| no-native | 10.7 (9.4 to 10.9) | 1.28x | 0.53 (0.50 to 0.60) | 0.59 (0.57 to 0.71) | 83 (82 to 96) | 5.9 (5.0 to 7.0) | 1956 |
| no-quant | 7.8 (7.4 to 8.0) | 0.93x | 0.49 (0.46 to 0.53) | 0.57 (0.52 to 0.61) | 120 (117 to 125) | 8.1 (6.9 to 8.4) | 3778 |
| no-prefix-cache | 8.9 (8.5 to 9.4) | 1.10x | 2.52 (2.51 to 2.55) | 2.56 (2.51 to 2.56) | 66 (65 to 69) | 6.6 (6.3 to 6.8) | 2366 |
| no-batching | 16.7 (15.6 to 19.3) | 2.06x | 0.15 (0.13 to 0.15) | 0.16 (0.15 to 0.18) | 57 (44 to 66) | 3.8 (3.6 to 4.3) | 2141 |
| final-q4_0 | 23.1 (21.3 to 24.5) | 2.84x | 0.15 (0.15 to 0.15) | 0.17 (0.16 to 0.18) | 42 (38 to 44) | 2.9 (2.6 to 3.0) | 1474 |

## 8 concurrent users

| Setup | Output tok/s | vs stock | First token p50, s | First token p95, s | Per token p50, ms | Full answer p95, s | Peak memory, MiB |
|---|---|---|---|---|---|---|---|
| stock | 14.8 (14.4 to 16.0) | 1.00x | 11.70 (10.76 to 12.97) | 32.76 (28.42 to 36.20) | 188 (182 to 198) | 42.8 (39.7 to 45.9) | 3995 |
| final | 52.8 (45.1 to 54.5) | 3.39x | 0.52 (0.48 to 0.56) | 1.56 (1.37 to 1.65) | 127 (119 to 145) | 9.2 (8.9 to 10.9) | 2463 |
| no-native | 22.2 (20.9 to 23.1) | 1.47x | 1.27 (1.24 to 1.37) | 4.27 (4.14 to 4.47) | 308 (293 to 323) | 23.0 (22.9 to 23.1) | 2013 |
| no-quant | 23.9 (23.5 to 24.2) | 1.60x | 1.32 (1.15 to 1.72) | 3.56 (2.89 to 3.65) | 280 (279 to 289) | 20.4 (19.9 to 21.9) | 3850 |
| no-prefix-cache | 15.7 (15.4 to 16.7) | 1.09x | 4.67 (3.67 to 5.34) | 21.70 (21.65 to 21.80) | 373 (309 to 376) | 42.1 (36.4 to 43.4) | 2367 |
| no-batching | 14.9 (14.2 to 16.3) | 0.98x | 24.42 (20.85 to 27.15) | 28.01 (25.74 to 31.95) | 65 (63 to 69) | 31.5 (29.0 to 36.2) | 2142 |
| final-q4_0 | 51.6 (48.8 to 55.8) | 3.45x | 0.99 (0.70 to 1.02) | 1.57 (1.40 to 1.83) | 121 (114 to 129) | 10.2 (9.0 to 10.4) | 1604 |

## Speculative decoding, 1 user

| Setup | Output tok/s | vs no-batching | First token p50, s | First token p95, s | Per token p50, ms | Full answer p95, s | Peak memory, MiB |
|---|---|---|---|---|---|---|---|
| no-batching | 15.4 (13.8 to 15.8) | 1.00x | 0.15 (0.14 to 0.16) | 0.17 (0.15 to 0.18) | 66 (66 to 72) | 4.2 (4.0 to 4.4) | 2141 |
| spec-draft | 14.1 (12.4 to 14.3) | 0.92x | 0.20 (0.20 to 0.22) | 0.24 (0.23 to 0.25) | 65 (59 to 83) | 5.0 (4.6 to 5.4) | 2936 |
| spec-ngram | 19.1 (15.7 to 20.5) | 1.24x | 0.14 (0.13 to 0.15) | 0.16 (0.15 to 0.17) | 51 (46 to 65) | 3.7 (3.2 to 4.2) | 2149 |

## Quality

| Precision | Perplexity change | Same top token as F16 | ARC-Easy accuracy (n=500) | Answers lost / gained vs F16 | Exact McNemar p |
|---|---|---|---|---|---|
| f16 | reference | reference | 91.2% | -0 / +0 | 1.00 |
| q8_0 | +0.06% | 97.8% | 91.4% | -1 / +2 | 1.00 |
| q4_k_m | +6.22% | 88.4% | 89.6% | -13 / +5 | 0.10 |
| q4_0 | +8.84% | 84.8% | 89.6% | -15 / +7 | 0.13 |

## Raw model speed by build and precision (llama-bench)

| Build | Precision | Prompt tok/s | Generate tok/s |
|---|---|---|---|
| portable | f16 | 4.3 (3.7 to 5.7) | 3.0 (2.8 to 3.3) |
| portable | q8_0 | 14.9 (11.0 to 16.0) | 4.0 (3.8 to 4.4) |
| avx2 | f16 | 76.8 (69.7 to 87.2) | 8.9 (8.5 to 9.4) |
| avx2 | q8_0 | 50.2 (46.0 to 55.4) | 12.5 (12.2 to 13.4) |
| avx2 | q4_0 | 73.1 (67.1 to 77.1) | 20.2 (18.7 to 22.4) |
| native | f16 | 80.2 (78.3 to 86.8) | 8.3 (8.1 to 8.8) |
| native | q8_0 | 272.7 (271.4 to 297.5) | 19.9 (15.6 to 24.4) |
| native | q4_0 | 271.4 (251.2 to 434.3) | 23.7 (19.7 to 25.3) |
| native | q4_k_m | 238.0 (223.2 to 327.5) | 17.7 (16.8 to 18.0) |
