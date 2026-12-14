# Coherent Parallel Drafting for Speculative Decoding in Looped Language Models

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
MODELS_DIR=/path/to/models bash scripts/download_models.sh
DRAFTERS_DIR=/path/to/drafters bash scripts/download_drafters.sh
```

`download_models.sh` fetches the four models of the paper from Hugging Face:
[Recurrent Llama 3.2](https://huggingface.co/smcleish/Recurrent-Llama-3.2-train-recurrence-32),
[Recurrent TinyLlama](https://huggingface.co/smcleish/Recurrent-TinyLlama-3T-train-recurrence-32),
[Recurrent OLMo-2](https://huggingface.co/smcleish/Recurrent-OLMo-2-0425-train-recurrence-32) and
[Huginn 3.5B](https://huggingface.co/tomg-group-umd/huginn-0125).
`download_drafters.sh` fetches the released [Floodgates drafters](https://huggingface.co/MisakiTaro0414/floodgates) of
Recurrent Llama 3.2, Recurrent TinyLlama and Huginn 3.5B; no drafter is released for Recurrent OLMo-2.
Set `MODELS_DIR` and `DRAFTERS_DIR` to the same directories when running the experiments (defaults: `models/` and `drafters/`).

## Prompts

`traces/<model>/<task>.jsonl.gz` holds the tokenized prompts of every benchmark. They are built as in
[Floodgates](https://github.com/MisakiTaro0414/floodgates): recorded from the evaluation harness of
[LoopSpec](https://github.com/kaist-flexml-lab/loopspec) (lm-evaluation-harness), with the prompts of Recurrent Llama 3.2
re-tokenized for Huginn 3.5B. The prompts that Floodgates also provides are token-identical to its traces; the traces here
cover the full benchmarks and add Recurrent OLMo-2 and Recurrent TinyLlama on BBH:

| Task | Problems | Prompt | Max. new tokens |
|:---|:---:|:---|:---:|
| `gsm8k` | 1,319 | 3-shot, chain of thought | 512 |
| `math500` | 500 | 4-shot | 2,048 |
| `humaneval` | 164 | 0-shot | 1,024 |
| `mbpp` | 378 | 0-shot | 1,024 |
| `bbh` | 6,511 | 3-shot, chain of thought | 1,024 |


## Running

```bash
CUDA_VISIBLE_DEVICES=0 MODEL=rl32 TASK=gsm8k METHOD=das-wave-cpd bash scripts/run.sh
```

Each call runs one setting and writes its results to `OUT` (default `results/`). `MODEL` is one of `rl32` (Recurrent Llama 3.2),
`tl32` (Recurrent TinyLlama), `olmo32` (Recurrent OLMo-2) and `huginn` (Huginn 3.5B); `TASK` is one of `gsm8k`, `math500`,
`humaneval`, `mbpp` and `bbh`; `METHOD` is one of `ar` (autoregressive sampling), `das-wave`, `das-wave-cpd`, `floodgates` and
`floodgates-cpd`. `VERIFY=bv` switches the speculative methods to block verification. The speedup of a method is measured
against the `ar` run of the same model, task, sampling configuration and seed.

`scripts/run.sh` calls the benchmark as follows:

| Method | Command |
|:---|:---|
| Autoregressive | `BENCH_MODE=plain python benchmarks/bench_raven_sample_all.py wave:24,1,32:rl32` |
| DAS-Wave | `BENCH_MODE=spec DAS_Q=sample python benchmarks/bench_raven_sample_all.py wave:24,1,32:rl32` |
| DAS-Wave w. CPD | `BENCH_MODE=spec DAS_Q=frozen python benchmarks/bench_raven_sample_all.py wave:24,1,32:rl32` |
| Floodgates | `BENCH_MODE=spec DAS_Q=sample python benchmarks/bench_raven_sample_all.py hybrid:24,1,32:<drafter dir>` |
| Floodgates w. CPD | `BENCH_MODE=spec DAS_Q=frozen python benchmarks/bench_raven_sample_all.py hybrid:24,1,32:<drafter dir>` |

`wave:J,k,W:<model>` runs DAS-Wave with `J` refinement rounds of `k` core iterations over a window of `W` draft positions;
`hybrid:J,k,W:<drafter dir>` seeds the window with the Floodgates drafter before the rounds. The paper uses `J=24`, `W=32`
and `k=1` (`k=2` on Huginn 3.5B). Environment variables of the benchmark:

| Variable | Description | Default |
|:---|:---|:---:|
| `TASK` | Benchmark | `gsm8k` |
| `TEMP`, `TOP_P` | Sampling temperature and nucleus | `1.0`, `0.7` |
| `DAS_Q` | `sample`: drafts resampled independently from the final proposals; `frozen`: CPD | `sample` |
| `VERIFY` | `token`: token-level verification; `bv`: block verification | `token` |
| `BENCH_MODE` | `plain`: autoregressive only; `spec`: speculative only; `both`: both on every problem | `both` |
| `SEED` | Problem `i` is decoded after `torch.cuda.manual_seed(SEED + i)` | `1000` |
| `N_PROBLEMS` | Number of problems | all |
| `SHARD` | `k/n`: every `n`-th problem starting at `k` (`SHARD=0/8` on `bbh`: the 814-problem subset) | none |
| `OUT` | Result directory | `results` |
| `MAX_NEW`, `STOP_STRS`, `TRACE` | Overrides of the task settings | per task |

Each run writes `<label>.json` (throughput and committed length per verification) and `<label>_outputs.jsonl` (the generated
tokens of every problem).

## Speedups

```bash
python evaluation/speedup.py results/
```

## Acknowledgements

This code is built on the inference engine of [Floodgates](https://github.com/MisakiTaro0414/floodgates) (Suleymanzade et al.,
2026; Apache License 2.0), including its DAS-Wave implementation, its released drafters, the construction of its prompt
traces and its speedup accounting up to the stop string. The prompts and stop strings follow
[LoopSpec](https://github.com/kaist-flexml-lab/loopspec). The models are the recurrent retrofits of Llama 3.2, TinyLlama and
OLMo-2 by McLeish et al. and [Huginn 3.5B](https://huggingface.co/tomg-group-umd/huginn-0125). Block verification follows
Sun et al. (2024).

## License

Apache License 2.0, inherited from Floodgates; see [LICENSE](LICENSE).
