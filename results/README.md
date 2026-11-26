# Results

| File | Content |
|---|---|
| [bench_summary.md](bench_summary.md) | `scripts/run_bench.sh` on the recommended configuration, and the comparison with the earlier PyTorch/XLA deployment |
| [accuracy_summary.md](accuracy_summary.md) | logits against FP32, FP8 against BF16 weights, audio word error rate, long context, GSM8K / MMLU |
| [sdk_2.33.0_vs_2.33.1.md](sdk_2.33.0_vs_2.33.1.md) | the same `scripts/run_bench.sh` runs on Neuron SDK 2.33.0 and 2.33.1, compared; first start and smoke test of every option on 2.33.1 |
| [bench/](bench/) | `summary.json` of each `scripts/run_bench.sh` run (`<profile>-<speculative option>.summary.json`) on Neuron SDK 2.33.1 |
| [bench/2.33.0/](bench/2.33.0/) | the same runs on Neuron SDK 2.33.0 |

A `summary.json` holds, per `vllm bench serve` run, the `vllm bench serve` metrics (`bench`); per needle prompt the
times to first token and the answer (`prefix_cache`); per media input the times and answers of the three runs (`mm`);
the GSM8K / MMLU scores (`accuracy`); and the prefix-cache counters from `/metrics` (`metrics_delta`).
