### banking: accuracy [95% interval]

| Strategy | llama-3.2-3b | ministral-3-3b | gemma-3-4b |
|---|---|---|---|
| Zero-shot | 54.5% [47%, 62%] | 62.3% [55%, 69%] | 59.1% [51%, 67%] |
| Written rules | 53.2% [45%, 61%] | 57.1% [49%, 65%] | 61.7% [54%, 69%] |
| Fixed examples | 69.5%* [62%, 77%] | 70.1% [63%, 77%] | 65.6% [58%, 73%] |
| Retrieved examples | 81.2%* [75%, 87%] | 83.8%* [78%, 90%] | 90.3%* [86%, 95%] |
| Reason first | 41.6% [34%, 49%] | 61.0% [53%, 69%] | 57.1% [49%, 65%] |

### banking: cost per call and unusable replies

| Strategy | Model | Prompt tokens | Output tokens | Unusable | Cut off | Fixed / broken vs zero-shot | Adjusted p |
|---|---|---|---|---|---|---|---|
| Zero-shot | llama-3.2-3b | 462 | 5 | 4/154 | 0/154 | - | - |
| Zero-shot | ministral-3-3b | 508 | 6 | 1/154 | 0/154 | - | - |
| Zero-shot | gemma-3-4b | 586 | 7 | 2/154 | 0/154 | - | - |
| Written rules | llama-3.2-3b | 647 | 5 | 9/154 | 0/154 | 7 / 9 | 1 |
| Written rules | ministral-3-3b | 700 | 6 | 4/154 | 0/154 | 5 / 13 | 1 |
| Written rules | gemma-3-4b | 783 | 7 | 1/154 | 0/154 | 6 / 2 | 1 |
| Fixed examples | llama-3.2-3b | 2097 | 5 | 1/154 | 0/154 | 30 / 7 | 0.0032 |
| Fixed examples | ministral-3-3b | 2217 | 6 | 0/154 | 0/154 | 20 / 8 | 0.5 |
| Fixed examples | gemma-3-4b | 2459 | 7 | 1/154 | 0/154 | 16 / 6 | 0.68 |
| Retrieved examples | llama-3.2-3b | 675 | 5 | 6/154 | 0/154 | 46 / 5 | 5.1e-08 |
| Retrieved examples | ministral-3-3b | 732 | 6 | 1/154 | 0/154 | 36 / 3 | 7.2e-07 |
| Retrieved examples | gemma-3-4b | 832 | 7 | 1/154 | 0/154 | 48 / 0 | 1.7e-13 |
| Reason first | llama-3.2-3b | 487 | 38 | 6/154 | 1/154 | 14 / 34 | 0.083 |
| Reason first | ministral-3-3b | 534 | 26 | 3/154 | 0/154 | 7 / 9 | 1 |
| Reason first | gemma-3-4b | 610 | 33 | 2/154 | 0/154 | 7 / 10 | 1 |

### billing: accuracy [95% interval]

| Strategy | llama-3.2-3b | ministral-3-3b | gemma-3-4b |
|---|---|---|---|
| Zero-shot | 5.0% [0%, 12%] | 45.0% [32%, 58%] | 31.7% [20%, 43%] |
| Written rules | 28.3%* [17%, 40%] | 40.0% [28%, 52%] | 40.0% [28%, 53%] |
| Fixed examples | 28.3%* [17%, 40%] | 38.3% [27%, 50%] | 38.3% [27%, 50%] |
| Reason first | 0.0% [0%, 0%] | 58.3% [47%, 70%] | 21.7% [12%, 33%] |
| Extract, then compute in code | 83.3%* [73%, 92%] | 96.7%* [92%, 100%] | 83.3%* [73%, 92%] |

### billing: cost per call and unusable replies

| Strategy | Model | Prompt tokens | Output tokens | Unusable | Cut off | Fixed / broken vs zero-shot | Adjusted p |
|---|---|---|---|---|---|---|---|
| Zero-shot | llama-3.2-3b | 181 | 18 | 0/60 | 0/60 | - | - |
| Zero-shot | ministral-3-3b | 171 | 29 | 0/60 | 0/60 | - | - |
| Zero-shot | gemma-3-4b | 171 | 26 | 0/60 | 0/60 | - | - |
| Written rules | llama-3.2-3b | 221 | 18 | 0/60 | 0/60 | 14 / 0 | 0.0022 |
| Written rules | ministral-3-3b | 211 | 29 | 0/60 | 0/60 | 3 / 6 | 1 |
| Written rules | gemma-3-4b | 211 | 25 | 0/60 | 0/60 | 6 / 1 | 1 |
| Fixed examples | llama-3.2-3b | 775 | 18 | 0/60 | 0/60 | 16 / 2 | 0.021 |
| Fixed examples | ministral-3-3b | 872 | 25 | 4/60 | 0/60 | 4 / 8 | 1 |
| Fixed examples | gemma-3-4b | 851 | 25 | 0/60 | 0/60 | 10 / 6 | 1 |
| Reason first | llama-3.2-3b | 297 | 192 | 1/60 | 0/60 | 0 / 3 | 1 |
| Reason first | ministral-3-3b | 288 | 248 | 1/60 | 0/60 | 15 / 7 | 1 |
| Reason first | gemma-3-4b | 290 | 190 | 0/60 | 0/60 | 8 / 14 | 1 |
| Extract, then compute in code | llama-3.2-3b | 220 | 49 | 0/60 | 0/60 | 47 / 0 | 3.3e-13 |
| Extract, then compute in code | ministral-3-3b | 212 | 75 | 0/60 | 0/60 | 32 / 1 | 1.7e-07 |
| Extract, then compute in code | gemma-3-4b | 213 | 68 | 0/60 | 0/60 | 33 / 2 | 7.2e-07 |
