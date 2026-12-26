# Speeding up language model serving on a 4-core CPU

A personal project: take a small open chat model served by llama.cpp with default settings, make it
faster and smaller, measure what each change contributes, and check what quality it costs.

**Result with 8 people asking at once** (median of 4 repeats, range in brackets)

| | Default setup | Optimized | Change |
|---|---|---|---|
| Output speed, all users together | 14.8 tok/s (14.4 to 16.0) | 52.8 tok/s (45.1 to 54.5) | 3.4x (3.1x to 3.8x) |
| Wait for the first word, median | 11.7 s | 0.52 s | 96% shorter |
| Wait for the first word, slowest 5% | 32.8 s | 1.56 s | 95% shorter |
| Full answer, slowest 5% | 42.8 s | 9.2 s | 79% shorter |
| Peak memory | 3,995 MiB | 2,463 MiB | 38% less |
| Perplexity on WikiText-2 sample | reference | +0.06% | within measurement error |
| ARC-Easy accuracy, 500 questions | 91.2% | 91.4% | no detectable difference |

With one user, output speed rose from 8.4 to 14.3 tok/s (1.7x) and the median first-word wait fell from 0.43 to 0.15 s.

**Hardware:** 4 virtual CPU cores of an Intel Xeon with AMX and AVX-512 at 2.3 GHz, 15 GB memory, no GPU, on a shared cloud machine.
**Model:** Qwen2.5 1.5B Instruct (Apache 2.0). **Server:** llama.cpp, from the source bundled with llama-cpp-python 0.3.38.

## What was changed

"Default" is an AVX2 build of llama-server running the 16-bit (F16) model with its default settings: 4 slots, with
batching and prompt caching already on. The optimized setup makes four changes:

1. **Compile for the actual CPU**, which turns on AMX and AVX-512 VNNI.
2. **Quantize to 8 bits** (Q8_0).
3. **Load the shared system prompt into every slot before traffic arrives**, so no user waits for it to be processed.
4. **Use 8 slots with 1,024 tokens each**, matched to the load, and load the model without memory mapping.

## What each change contributes

Each row removes one thing from the optimized setup. 8 users.

| Setup | Output tok/s | First word, median s | First word, slowest 5%, s |
|---|---|---|---|
| Optimized | 52.8 | 0.52 | 1.56 |
| without the CPU-specific build | 22.2 | 1.27 | 4.27 |
| without quantization | 23.9 | 1.32 | 3.56 |
| without prompt caching | 15.7 | 4.67 | 21.70 |
| without batching (one slot) | 14.9 | 24.42 | 28.01 |

The changes depend on each other. AMX speeds up prompt processing about 5x for the 8-bit model (50 to 273 tok/s) and
hardly at all for the 16-bit one (77 to 80 tok/s), so neither the build nor the quantization is worth much alone.

## What did not work, or has a cost

- **4-bit was rejected as the default.** Q4_0 cuts memory to 1,604 MiB and is faster for one user (23.1 against 14.3 tok/s),
  but gives no more throughput with 8 users, and perplexity rises 8.8%. ARC-Easy fell from 91.2% to 89.6%, a drop too
  small to be conclusive with 500 questions (p = 0.13). It suits a machine that is short of memory.
- **A draft model did not help.** Speculative decoding with Qwen2.5 0.5B had 53% of drafted tokens accepted, but ran at
  0.92x the speed (0.79x to 1.04x) and used 37% more memory, because both models compete for the same 4 cores.
- **N-gram speculation looks promising but is not proven.** It ran at 1.24x for one user, with a range of 0.99x to 1.48x.
- **Batching trades single-user speed for throughput.** One slot gives a lone user 16.7 tok/s against 14.3 with 8 slots.
  With 8 users batched, each sees a token every 127 ms, against 65 ms when served one at a time after a long queue.
- **Check how a packaged build was compiled.** The conda-forge CPU package tested here (13636, `cpu_mkl`) reported only
  SSE3 support. The `portable` build, made here from the same source as the others with vector instructions off, generated
  3.0 tok/s where the AVX2 build reached 8.9. It is not used as the baseline because that would flatter the result.

## How it was measured

- **Load:** synthetic customer-support questions for a fictional shop. Each request has a prompt of about 465 tokens, nearly all of it
  a shared system prompt, and an answer of up to 64 tokens. Every question within a run is different. Each user sends the next
  question when the last answer ends: 4 requests with 1 user, then 24 with 8 users.
- **Repeats:** 4 per setup, interleaved, with a fresh server each time. "Slowest 5%" is the 95th percentile of the 24 requests in a run,
  so it rests on one or two requests. The table shows the median over repeats.
- **Quality:** perplexity and token agreement on 40 blocks of 512 tokens of WikiText-2, and the same 500 ARC-Easy test questions for
  every precision, compared question by question. The perplexity values are not comparable with published ones.
- **Full tables:** [results/summary.md](results/summary.md). Raw data is in `results/`.

## Limits

- Speeds on this shared machine drift: the same raw benchmark varied by up to about 1.7x between runs. Trust the ratios more than the
  absolute speeds, and expect other numbers on other hardware. A CPU without AMX will gain much less.
- The gain from prompt caching depends on users sharing a long prompt, as they do here.
- Part of the memory saving comes from a smaller context: 8,192 tokens in total instead of the model's full 32,768.
- This is a benchmark, not a production deployment. The load is synthetic and the two quality checks are narrow.
- The measured 4-bit and 8-bit files were made with the conda-forge llama.cpp tools. `setup.sh` makes them with the native build.

## Run it

Needs Linux on x86-64, gcc, cmake, ninja, curl, unzip, python3 and about 12 GB of disk. No Python packages are needed.

```bash
scripts/setup.sh                       # about 10 minutes on 4 cores
python3 -m unittest discover tests
scripts/run_quality.sh                 # about 30 minutes
OUT=my-results scripts/run_bench.sh    # about an hour, keep the machine idle
python3 scripts/analyze.py results     # rebuilds results/summary.md
```

`run_quality.sh` overwrites `results/quality`. To analyze your own speed run, copy that folder into `my-results` first.
`configs.json` holds every server setting that was tested.
