# Neuron SDK 2.33.0 against 2.33.1

This repository was first validated on the Neuron SDK 2.33.0 DLAMI and then moved to the 2.33.1 DLAMI. This file
records what changed in the software, what was run again on 2.33.1, and how the results compare. The 2.33.0 numbers
are the ones published before the move ([bench/2.33.0/](bench/2.33.0/)); the 2.33.1 numbers are in
[bench/](bench/) and [bench_summary.md](bench_summary.md).

## 1. Software

| Component | 2.33.0 | 2.33.1 |
|---|---|---|
| DLAMI | `Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.33.0 20261020` | `Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.33.1 20261112` |
| DLAMI vLLM venv | `/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0` | same |
| vllm-neuron / vLLM / torch | 0.29.0.1.2.0 / 0.29.0 / 2.13.0 | same |
| neuronx-cc / nki | 2.28.7631.0 / 0.7.0 | same |
| libtorch-neuronx-lite | 2.13.0.1.0.3112 | 2.13.0.1.0.4089 |
| Neuron system packages | not recorded | aws-neuronx-runtime-lib 2.35.33.0, aws-neuronx-collectives 2.35.49.0, aws-neuronx-dkms 2.31.8.0, aws-neuronx-oci-hook 2.19.74.0, aws-neuronx-tools 2.33.38.0 |
| `requirements/serve-freeze.txt` | 370 packages | 349 packages |

- libtorch-neuronx-lite is the only Neuron Python package that changed. The other changes in the DLAMI venv are 91
  minor version updates of non-Neuron packages (for example openai, anthropic, xgrammar, mistral_common, pydantic,
  starlette), 22 removed packages (the Scrapy / Twisted stack, lxml, pyOpenSSL, ...) and one added package
  (neuron-agentic-development 1.4).
- The DLAMI's vllm-neuron sources are identical to vllm-neuron `release-0.29.0.1.2.0`, the base of the patches. The
  three patches apply unchanged and the tree hashes match [sources.lock.json](../sources.lock.json), so the model
  code is the same on both versions.

## 2. What ran on 2.33.1

On one trn2.48xlarge with the 2.33.1 DLAMI, following the README:

- Steps 1-2: `check_host.sh` all checks passed; `setup_venv.sh` venv ready (16 minutes; the wheel downloads from PyPI
  were slow in that Region); `setup_source.sh` applied the patches and matched the lock file; the weights matched
  `weights.lock.json`.
- `scripts/run_bench.sh` on `1m` / MTP k=3, `1m_c4` / MTP k=3 and `1m_c4` / off, each on a server started from an
  empty compile cache, right after `scripts/smoke_test.sh` (13 pass, 0 fail on each).
- First start and smoke test of the other options: `1m` with `dflash`, `mtp1` and `mtp2`; `8k` and `8k_torch` with
  MTP k=3 (section 4).

Not run again on 2.33.1: the accuracy measurements of [accuracy_summary.md](accuracy_summary.md) (logits against
FP32, FP8 against BF16, LibriSpeech, MMLU-Pro), the natural-text speculative-decoding measurements of
[speculative-decoding.md](../docs/speculative-decoding.md), and restarts from a filled compile cache.

## 3. `scripts/run_bench.sh`

Change = 2.33.1 against 2.33.0. Lower is better for times, higher for tok/s. `vllm bench serve` rows use random-token
prompts with `--ignore-eos`; mean ITL is the time of one decode step, which emits 1-4 tokens with MTP k=3, so mean
TPOT is about mean ITL ÷ the number of tokens per step.

### 3.1 `1m`, MTP k=3

| Workload | Metric | 2.33.0 | 2.33.1 | Change |
|---|---|---|---|---|
| 512 in / 128 out, c1 | mean TTFT | 213.9 ms | 208.7 ms | -2.4 % |
| | mean TPOT | 15.01 ms | 14.91 ms | -0.7 % |
| | mean ITL | 23.87 ms | 23.71 ms | -0.7 % |
| | output tok/s | 60.36 | 60.86 | +0.8 % |
| 512 in / 128 out, c4 | mean TTFT | 395.5 ms | 356.1 ms | -10.0 % |
| | mean TPOT | 33.86 ms | 27.53 ms | -18.7 % |
| | mean ITL | 51.61 ms | 45.78 ms | -11.3 % |
| | output tok/s | 101.23 | 123.45 | +21.9 % |
| 8,192 in / 512 out, c1 | mean TTFT | 889.8 ms | 875.2 ms | -1.6 % |
| | mean TPOT | 10.65 ms | 11.52 ms | +8.2 % |
| | mean ITL | 24.79 ms | 24.54 ms | -1.0 % |
| | output tok/s | 80.87 | 75.69 | -6.4 % |
| 8,192 in / 512 out, c4 | mean TTFT | 1,732.7 ms | 1,603.5 ms | -7.5 % |
| | mean TPOT | 29.62 ms | 24.57 ms | -17.1 % |
| | mean ITL | 50.46 ms | 44.68 ms | -11.5 % |
| | output tok/s | 115.46 | 130.17 | +12.7 % |
| 32,768 in / 256 out, c1 | mean TTFT | 3,686.7 ms | 3,671.8 ms | -0.4 % |
| | mean TPOT | 16.16 ms | 17.08 ms | +5.7 % |
| | mean ITL | 24.56 ms | 24.60 ms | +0.2 % |
| | output tok/s | 32.79 | 31.89 | -2.7 % |
| 131,072 in / 128 out, c1 | mean TTFT | 15,761.5 ms | 15,692.5 ms | -0.4 % |
| | mean TPOT | 17.09 ms | 16.49 ms | -3.5 % |
| | mean ITL | 26.68 ms | 26.84 ms | +0.6 % |
| | output tok/s | 7.14 | 7.20 | +0.8 % |
| 30K needle | TTFT first | 3.240 s | 3.219 s | -0.6 % |
| | TTFT identical repeat | 0.296 s | 0.291 s | -1.7 % |
| | TTFT follow-up turn | 0.307 s | 0.297 s | -3.3 % |
| | answer, prefix hit rate | Biscuit-42, 0.6624 | Biscuit-42, 0.6624 | same |
| 940K needle | TTFT first | 148.840 s | 148.556 s | -0.2 % |
| | TTFT identical repeat | 3.380 s | 3.589 s | +6.2 % |
| | TTFT follow-up turn | 3.198 s | 3.452 s | +7.9 % |
| | answer, prefix hit rate | 7492-ALPHA, 0.6663 | 7492-ALPHA, 0.6663 | same |
| image (median of 3) | TTFT / total | 0.22 / 0.25 s | 0.22 / 0.25 s | answers identical |
| video (median of 3) | TTFT / total | 0.33 / 0.41 s | 0.29 / 0.37 s | answers identical |
| audio (median of 3) | TTFT / total | 0.22 / 0.41 s | 0.22 / 0.39 s | answers identical |
| GSM8K (200 questions) | score (wall time) | 98.0 % (196 s) | 98.0 % (170 s) | same score, time -13.4 % |
| MMLU (200 questions) | score (wall time) | 79.5 % (46 s) | 79.5 % (44 s) | same score, time -4.8 % |

HBM per logical core (limit 24 GiB): 20.96 GiB at the start of the benchmark on both (mean of 64 cores), 21.67 GiB
(2.33.0) and 21.66 GiB (2.33.1) on the busiest core after the 940K prompt. First start from an empty compile cache:
1,877 s (2.33.0), 1,853 s (2.33.1). Compile cache after the run: 15 GB on both.

### 3.2 `1m_c4`, MTP k=3

| Workload | Metric | 2.33.0 | 2.33.1 | Change |
|---|---|---|---|---|
| 512 in / 128 out, c1 | mean TTFT | 200.1 ms | 194.2 ms | -2.9 % |
| | mean TPOT | 16.01 ms | 16.62 ms | +3.8 % |
| | mean ITL | 23.55 ms | 23.35 ms | -0.8 % |
| | output tok/s | 57.29 | 55.53 | -3.1 % |
| 512 in / 128 out, c4 | mean TTFT | 364.8 ms | 351.5 ms | -3.7 % |
| | mean TPOT | 29.93 ms | 26.20 ms | -12.5 % |
| | mean ITL | 49.86 ms | 41.96 ms | -15.8 % |
| | output tok/s | 114.17 | 134.73 | +18.0 % |
| 8,192 in / 512 out, c1 | mean TTFT | 877.7 ms | 864.7 ms | -1.5 % |
| | mean TPOT | 7.99 ms | 11.70 ms | +46.5 % |
| | mean ITL | 23.73 ms | 23.95 ms | +0.9 % |
| | output tok/s | 103.23 | 74.79 | -27.5 % |
| 8,192 in / 512 out, c4 | mean TTFT | 1,610.9 ms | 1,581.1 ms | -1.8 % |
| | mean TPOT | 24.58 ms | 22.17 ms | -9.8 % |
| | mean ITL | 50.82 ms | 43.78 ms | -13.8 % |
| | output tok/s | 135.93 | 146.30 | +7.6 % |
| 32,768 in / 256 out, c1 | mean TTFT | 3,682.4 ms | 3,670.0 ms | -0.3 % |
| | mean TPOT | 12.72 ms | 17.36 ms | +36.5 % |
| | mean ITL | 24.71 ms | 24.09 ms | -2.5 % |
| | output tok/s | 36.96 | 31.61 | -14.5 % |
| 131,072 in / 128 out, c1 | mean TTFT | 15,722.2 ms | 15,680.0 ms | -0.3 % |
| | mean TPOT | 21.04 ms | 17.10 ms | -18.7 % |
| | mean ITL | 26.46 ms | 26.59 ms | +0.5 % |
| | output tok/s | 6.96 | 7.17 | +3.0 % |
| 30K needle | TTFT first | 3.224 s | 3.229 s | +0.2 % |
| | TTFT identical repeat | 0.271 s | 0.293 s | +8.1 % |
| | TTFT follow-up turn | 0.284 s | 0.285 s | +0.4 % |
| | answer, prefix hit rate | Biscuit-42, 0.6624 | Biscuit-42, 0.6624 | same |
| 940K needle | TTFT first | 148.472 s | 148.576 s | +0.1 % |
| | TTFT identical repeat | 3.095 s | 3.569 s | +15.3 % |
| | TTFT follow-up turn | 2.936 s | 3.481 s | +18.6 % |
| | answer, prefix hit rate | 7492-ALPHA, 0.6663 | 7492-ALPHA, 0.6663 | same |
| image (median of 3) | TTFT / total | 0.22 / 0.24 s | 0.21 / 0.24 s | answers identical |
| video (median of 3) | TTFT / total | 0.32 / 0.40 s | 0.28 / 0.36 s | answers identical |
| audio (median of 3) | TTFT / total | 0.21 / 0.38 s | 0.21 / 0.38 s | answers identical |
| GSM8K (200 questions) | score (wall time) | 98.0 % (180 s) | 98.0 % (156 s) | same score, time -13.3 % |
| MMLU (200 questions) | score (wall time) | 79.5 % (43 s) | 79.5 % (42 s) | same score, time -4.1 % |

2.33.0 recorded no HBM or first-start value for this configuration. On 2.33.1: HBM 20.66 GiB at ready (mean), 21.43
GiB on the busiest core after the 940K prompt; first start 1,667 s.

### 3.3 `1m_c4`, speculation off

| Workload | Metric | 2.33.0 | 2.33.1 | Change |
|---|---|---|---|---|
| 512 in / 128 out, c1 | mean TTFT | 201.2 ms | 191.6 ms | -4.8 % |
| | mean TPOT | 15.91 ms | 15.84 ms | -0.5 % |
| | mean ITL | 15.91 ms | 15.84 ms | -0.5 % |
| | output tok/s | 57.59 | 58.09 | +0.9 % |
| 512 in / 128 out, c4 | mean TTFT | 494.3 ms | 473.9 ms | -4.1 % |
| | mean TPOT | 24.76 ms | 24.59 ms | -0.7 % |
| | mean ITL | 24.76 ms | 24.59 ms | -0.7 % |
| | output tok/s | 140.57 | 142.22 | +1.2 % |
| 8,192 in / 512 out, c1 | mean TTFT | 875.6 ms | 862.4 ms | -1.5 % |
| | mean TPOT | 16.08 ms | 15.95 ms | -0.8 % |
| | mean ITL | 16.08 ms | 15.95 ms | -0.8 % |
| | output tok/s | 56.30 | 56.81 | +0.9 % |
| 8,192 in / 512 out, c4 | mean TTFT | 2,091.7 ms | 2,064.8 ms | -1.3 % |
| | mean TPOT | 24.84 ms | 24.74 ms | -0.4 % |
| | mean ITL | 24.84 ms | 24.74 ms | -0.4 % |
| | output tok/s | 138.46 | 139.19 | +0.5 % |
| 32,768 in / 256 out, c1 | mean TTFT | 3,366.7 ms | 3,354.7 ms | -0.4 % |
| | mean TPOT | 16.46 ms | 16.35 ms | -0.6 % |
| | mean ITL | 16.49 ms | 16.40 ms | -0.5 % |
| | output tok/s | 33.84 | 34.02 | +0.5 % |
| 131,072 in / 128 out, c1 | mean TTFT | 14,204.3 ms | 14,194.0 ms | -0.1 % |
| | mean TPOT | 17.68 ms | 17.45 ms | -1.3 % |
| | mean ITL | 18.36 ms | 18.32 ms | -0.2 % |
| | output tok/s | 7.78 | 7.80 | +0.2 % |
| 30K needle | TTFT first | 2.909 s | 2.898 s | -0.4 % |
| | TTFT identical repeat | 0.275 s | 0.280 s | +1.8 % |
| | TTFT follow-up turn | 0.269 s | 0.279 s | +3.7 % |
| | answer, prefix hit rate | Biscuit-42, 0.6659 | Biscuit-42, 0.6659 | same |
| 940K needle | TTFT first | 136.613 s | 136.698 s | +0.1 % |
| | TTFT identical repeat | 2.856 s | 3.485 s | +22.0 % |
| | TTFT follow-up turn | 2.989 s | 3.471 s | +16.1 % |
| | answer, prefix hit rate | 7492-ALPHA, 0.6667 | 7492-ALPHA, 0.6667 | same |
| image (median of 3) | TTFT / total | 0.22 / 0.27 s | 0.21 / 0.26 s | answers identical |
| video (median of 3) | TTFT / total | 0.27 / 0.43 s | 0.23 / 0.39 s | answers identical |
| audio (median of 3) | TTFT / total | 0.21 / 0.62 s | 0.21 / 0.61 s | answers identical |
| GSM8K (200 questions) | score (wall time) | 97.0 % (277 s) | 97.0 % (273 s) | same score, time -1.5 % |
| MMLU (200 questions) | score (wall time) | 79.5 % (41 s) | 79.5 % (39 s) | same score, time -3.7 % |

2.33.0 recorded no HBM or first-start value for this configuration. On 2.33.1: HBM 20.20 GiB at ready (mean), 20.24
GiB on the busiest core after the 940K prompt; first start 1,389 s.

## 4. Other configurations: first start and smoke test (2.33.1)

Each from an empty compile cache; first start = `scripts/serve.sh` start until `/v1/models` answers. 2.33.0 recorded
these values only for `1m` / MTP k=3.

| Configuration | First start | HBM at ready (mean of 64 cores) | Compile cache | `smoke_test.sh` |
|---|---|---|---|---|
| `1m` / `mtp3` | 1,853 s (2.33.0: 1,877 s) | 20.86 GiB | 15 GB | 13 pass, 0 fail |
| `1m` / `mtp2` | 1,944 s | 20.82 GiB | 15 GB | 13 pass, 0 fail |
| `1m` / `mtp1` | 1,834 s | 20.64 GiB | 14 GB | 13 pass, 0 fail |
| `1m` / `dflash` | 1,794 s | 20.23 GiB | 15 GB | 13 pass, 0 fail |
| `1m_c4` / `mtp3` | 1,667 s | 20.66 GiB | 12 GB | 13 pass, 0 fail |
| `1m_c4` / `off` | 1,389 s | 20.20 GiB | 9 GB | 13 pass, 0 fail |
| `8k` / `mtp3` | 2,094 s | 18.50 GiB | 18 GB | 10 pass, 0 fail (`--no-mm`) |
| `8k_torch` / `mtp3` | 2,055 s | 18.74 GiB | 16 GB | 10 pass, 0 fail (`--no-mm`) |

No server log of these starts has an error or a traceback.

## 5. Reading the differences

- **Prefill** is the same or slightly faster: TTFT 0.1-4.8 % lower on every `vllm bench serve` row at concurrency 1
  and 1.3-10.0 % lower at concurrency 4; the cold 30K and 940K needle prompts within ±0.6 %.
- **Decode without speculation** is the same or slightly faster: TPOT -0.4 % to -1.3 % on every row of `1m_c4` / off.
- **Decode at concurrency 4 with MTP k=3** is faster: mean ITL -11 % to -16 %, output throughput +8 % to +22 % on
  `1m` and `1m_c4`. One run each.
- **Concurrency 1 with MTP k=3**: the decode step is unchanged (mean ITL -2.5 % to +0.9 %). TPOT follows the number of
  accepted drafts, which on random-token prompts varies from run to run (next section). On natural text, GSM8K took
  13 % less wall time on both `1m` and `1m_c4` with the same scores.
- **940K prefix-cache hits** take 0.2-0.6 s longer (section 5.2). The 30K hits are within ±0.03 s.
- **Accuracy and answers**: GSM8K and MMLU scores, the needle answers and the image / video / audio answers are
  identical on all three configurations.
- **HBM, compile time and cache size** are unchanged on `1m` / MTP k=3.

No code or configuration change was needed for 2.33.1.

### 5.1 Concurrency 1 TPOT with MTP k=3

The 8K and 32K rows of `1m_c4` / MTP k=3 showed TPOT +46.5 % and +36.5 % with unchanged ITL. The same
`vllm bench serve` rows (same arguments and seeds) were run again on the same 2.33.1 server right after the benchmark:

| Run | mean TPOT | mean ITL | tokens per step |
|---|---|---|---|
| 8K c1, `run_bench.sh` (2.33.1) | 11.70 ms | 23.95 ms | 2.05 |
| 8K c1, same seed, run again twice | 10.11 / 9.44 ms | 23.90 / 23.46 ms | 2.36 / 2.48 |
| 8K c1, two other seeds | 11.74 / 10.69 ms | 23.69 / 23.44 ms | 2.02 / 2.19 |
| 32K c1, `run_bench.sh` / run again (2.33.1) | 17.36 / 15.83 ms | 24.09 / 24.13 ms | 1.39 / 1.52 |
| 8K c1 on 2.33.0, `1m_c4` / `1m` | 7.99 / 10.65 ms | 23.73 / 24.79 ms | 2.97 / 2.33 |
| 32K c1 on 2.33.0, `1m_c4` / `1m` | 12.72 / 16.16 ms | 24.71 / 24.56 ms | 1.94 / 1.52 |

Identical requests on the same server produce different random-token continuations, so the number of accepted drafts
changes between runs: 9.44-11.74 ms at 8K on one 2.33.1 server, 7.99-10.65 ms between the two 2.33.0 runs. The
decode step time is unchanged, and the 128K row of `1m_c4` moved the other way (TPOT -18.7 %). This is run-to-run
variation of draft acceptance, not a slower decode.

### 5.2 940K prefix-cache hits

| Configuration | 2.33.0 repeat / follow-up | 2.33.1 repeat / follow-up |
|---|---|---|
| `1m` / MTP k=3 | 3.380 / 3.198 s | 3.589 / 3.452 s |
| `1m_c4` / MTP k=3 | 3.095 / 2.936 s | 3.569 / 3.481 s |
| `1m_c4` / off | 2.856 / 2.989 s | 3.485 / 3.471 s |

The hit rate is identical, and the increase also appears without speculation. Three more rounds on the 940K prompt on
the 2.33.1 `1m_c4` / off server (9 hits) took 3.41-3.70 s at the client; the server's `/metrics` attributed 0.42-0.43
s of each to prefill on the device and 0.02 s to queueing. Most of the rest is CPU work on the 940K-token request:
applying the chat template and tokenizing take 1.9-2.2 s (transformers, tokenizers and jinja2 have the same versions
on both). Request parsing and validation take 0.02 s with both the 2.33.0 and the 2.33.1 package versions. The 2.33.0
summaries have no TTFT breakdown, so the cause of the extra 0.2-0.6 s was not isolated. It is 0.4 % of the 148.6 s
cold prefill, and no other row changed.
