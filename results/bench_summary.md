# Benchmark results

All numbers from `scripts/run_bench.sh` on one trn2.48xlarge (Neuron SDK 2.33.1, vllm-neuron 0.29.0.1.2.0 with the
patches of this repository, PyTorch native backend), each on a freshly started server. TTFT = time to first token,
TPOT = time per output token after the first; `vllm bench serve` rows use random-token prompts with `--ignore-eos`.
Summaries: [bench/](bench/).

## 1. Recommended configuration: `1m`, MTP k=3

| Workload | TTFT | TPOT | Output tok/s |
|---|---|---|---|
| 512 in / 128 out, concurrency 1 | 209 ms | 14.9 ms | 60.9 |
| 512 in / 128 out, concurrency 4 | 356 ms (mean) | 27.5 ms | 123.4 |
| 8,192 in / 512 out, concurrency 1 | 875 ms | 11.5 ms | 75.7 |
| 8,192 in / 512 out, concurrency 4 | 1,603 ms (mean) | 24.6 ms | 130.2 |
| 32,768 in / 256 out, concurrency 1 | 3,672 ms | 17.1 ms | 31.9 |
| 131,072 in / 128 out, concurrency 1 | 15,693 ms | 16.5 ms | 7.2 |
| 30K needle prompt: first / repeat / follow-up | 3.22 / 0.29 / 0.30 s | — | — |
| 940K needle prompt: first / repeat / follow-up | 148.6 / 3.59 / 3.45 s | — | — |
| image / video / audio (TTFT, median of 3) | 0.22 / 0.29 / 0.22 s | — | — |
| image / video / audio (total time, median of 3) | 0.25 / 0.37 / 0.39 s | — | — |

GSM8K 98.0 %, MMLU 79.5 % (200 questions each). HBM per logical core: 20.96 GiB at ready, 21.66 GiB on the busiest
core after the 940K prompt (limit 24 GiB). First start from an empty compile cache: 1,853 s.

GSM8K / MMLU wall time with 4 workers: 170 s / 44 s. Summary: [bench/1m-mtp3.summary.json](bench/1m-mtp3.summary.json).

A 940K prefix-cache hit spends about 0.4 s on the device; most of the rest is CPU work in the server (chat template
and tokenization of the 940K-token prompt take about 2 s), so it varies with host CPU load. Repeated measurements on
one instance (`1m_c4`, speculation off) gave about 2.7 s; the 3.59 / 3.45 s above were measured under higher host
load.

## 2. Native backend against the earlier PyTorch/XLA deployment

The earlier deployment of this model used the vllm-neuron PyTorch/XLA backend (Neuron SDK 2.32, vllm-neuron 0.24,
[mimo-v2.6-flash-vllm-neuron-pytorch-xla](https://github.com/terrificdm/mimo-v2.6-flash-vllm-neuron-pytorch-xla)) with
a 1M context and 4 sequences and no speculative decoding. The same suite ran on the native `1m_c4` profile (1M
context, 4 sequences) without speculation and with MTP k=3.

Configuration differences:

| | PyTorch/XLA deployment | native `1m_c4` |
|---|---|---|
| software | Neuron SDK 2.32, vllm-neuron 0.24, vLLM 0.24 | Neuron SDK 2.33, vllm-neuron 0.29, vLLM 0.29 |
| expert weights | FP8 codes × BF16 activations (converted checkpoint) | FP8 codes × BF16 activations (encoded at load time) |
| `--max-num-batched-tokens` / prefill buckets | 4096 / [4096] | 8192 / [512, 1024, 8192] |
| decode | graphs per context-length bucket (4K-1M) | one graph per batch bucket, NKI kernel reads only the used KV |
| KV pool | 36,864 × 32 tokens; admission capped at 1 running request at 1M | 38,587 × 32 tokens; admission by actual length, 4 running requests |
| expert placement | linear | placement3_s5 |
| multimodal limits | 2 images, 1 video, 1 audio per request; images capped at about 1024×1024 | 64 / 4 / 8 per request |
| speculative decoding | none | off and MTP k=3 |

Throughput and latency (`vllm bench serve`):

| Workload | Metric | PyTorch/XLA | native, spec off | native, MTP k=3 |
|---|---|---|---|---|
| 512 in / 128 out, c1 | TTFT | 198.0 ms | 191.6 ms | 194.2 ms |
| | TPOT | 47.75 ms | 15.84 ms | 16.62 ms |
| | output tok/s | 20.44 | 58.09 | 55.53 |
| 512 in / 128 out, c4 | mean TTFT | 16,587 ms | 474 ms | 351 ms |
| | TPOT | 47.69 ms | 24.59 ms | 26.20 ms |
| | output tok/s | 20.49 | 142.22 | 134.73 |
| 8,192 in / 512 out, c1 | TTFT | 1,069 ms | 862 ms | 865 ms |
| | TPOT | 48.28 ms | 15.95 ms | 11.70 ms |
| | output tok/s | 19.89 | 56.81 | 74.79 |
| 8,192 in / 512 out, c4 | mean TTFT | 58,694 ms | 2,065 ms | 1,581 ms |
| | output tok/s | 19.98 | 139.19 | 146.30 |
| 32,768 in / 256 out, c1 | TTFT | 4,261 ms | 3,355 ms | 3,670 ms |
| | TPOT | 50.78 ms | 16.35 ms | 17.36 ms |
| 131,072 in / 128 out, c1 | TTFT | 18,491 ms | 14,194 ms | 15,680 ms |
| | TPOT | 221.42 ms | 17.45 ms | 17.10 ms |

Long prompts and prefix cache (needle prompts, 64 output tokens):

| Prompt | Request | PyTorch/XLA | native, spec off | native, MTP k=3 |
|---|---|---|---|---|
| 30,005 tokens | first / identical repeat / follow-up turn | 3.864 / 0.274 / 0.280 s | 2.898 / 0.280 / 0.279 s | 3.229 / 0.293 / 0.285 s |
| 940,004 tokens | first / identical repeat / follow-up turn | 204.98 / 3.302 / 3.311 s | 136.70 / 3.485 / 3.471 s | 148.58 / 3.569 / 3.481 s |

Image / video / audio (median of 3, thinking off, greedy; answers identical on all three):

| Input | PyTorch/XLA TTFT / total | native, spec off | native, MTP k=3 |
|---|---|---|---|
| image `number_739.png` | 0.22 / 0.37 s | 0.21 / 0.26 s | 0.21 / 0.24 s |
| video `digits_1234.mp4` | 0.27 / 0.75 s | 0.23 / 0.39 s | 0.28 / 0.36 s |
| audio `jfk.wav` | 0.22 / 1.46 s | 0.21 / 0.61 s | 0.21 / 0.38 s |

Accuracy (200 questions each; wall time with 4 workers):

| Task | PyTorch/XLA | native, spec off | native, MTP k=3 |
|---|---|---|---|
| GSM8K | 98.0 % (1,981 s) | 97.0 % (273 s) | 98.0 % (156 s) |
| MMLU | 80.5 % (49 s) | 79.5 % (39 s) | 79.5 % (42 s) |

Reading the comparison:

- **Decode** is about 3× faster at up to 32K context and 12.7× at 128K: the native decode kernel's cost follows the
  actual context, while the XLA deployment's 128K request ran in its 512K decode bucket.
- **Concurrency 4**: the XLA deployment admitted one request at a time at 1M (its KV pool held one 1M sequence), so
  its c4 rows are mostly queueing. The native scheduler admits by actual length and runs all 4.
- **Long prompts** prefill 19-33 % faster.
- **940K prefix-cache hits** (3.3-3.6 s in all three columns) are mostly CPU work in the server and vary with host
  load (about 2.7 s in repeated native measurements on one instance), so the differences between the columns should
  not be read as a backend difference.
- **Short prompts** reach the first token slightly faster than before (192 ms against 198 ms); without the 512-token
  prefill bucket the native server took 253 ms, because a 512-token prompt was padded to 1024 tokens.
- **MTP k=3** helps where drafts are accepted (8K row: TPOT 16.0 → 11.7 ms; GSM8K 43 % less wall time) and costs
  8-11 % prefill time on long prompts; on the random-token rows it gains little, and at concurrency 4 with short
  prompts it lowers throughput (142.2 → 134.7 tok/s). How many random-token drafts are accepted varies from run to
  run: the 8K row's TPOT was 9.4-11.7 ms in repeated runs on the same server.
- Accuracy differences are within the noise of 200 questions (paired McNemar p ≈ 0.6).
- First start from an empty compile cache: 105 minutes on the XLA deployment, 31 minutes native (`1m`, MTP k=3).
