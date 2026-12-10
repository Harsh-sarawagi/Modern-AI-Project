# Batched Autoregressive Generation with KV Cache

## Problem and methodology

Implement manual autoregressive decoding for `Qwen/Qwen2.5-0.5B-Instruct` and compare cached versus uncached decoding and sequential versus batched prompts. The [original notebook](notebooks/parallel_generation.ipynb) retains every code cell, explanation and saved result.

Batching processes multiple independent prompts together. Each sequence still generates its next token using its preceding tokens; this does not parallelize future token positions within a sequence. The KV cache reuses previous attention keys and values so later forward passes only need the newest input token, rather than recomputing the entire growing prefix.

## Implementation and experimental setup

The original model runs on CPU in float32 and evaluation mode, using `torch.no_grad()`. Four prompts cover gravity, Python lists/tuples, sky color and machine learning. Chat templates add the assistant-generation prefix. Left padding produces a `(4, 51)` initial batch, with real-token lengths `[33, 42, 47, 51]`; mask-derived position IDs exclude padding from logical positions.

`decode_batch` supports greedy argmax or temperature sampling (demonstrated at T=0.8 with `torch.manual_seed(0)`), a 128-new-token cap, per-sequence EOS tracking, attention-mask growth and cached/uncached paths. Finished rows emit padding and remain in the batch until all rows finish. Cached forward passes use input shapes `(4, 51)`, then `(4, 1)` while masks grow from `(4, 51)` through `(4, 54)` in the displayed four-step check.

`src/generation.py` contains unchanged decoding and first-logit-check functions. Its small explicit `load_model()` initializer defers the original tokenizer/model setup until requested; it retains CPU float32 and left padding. `src/benchmarking.py` contains the original timing helper. Neither module runs benchmarks or downloads models on import.

## Saved results and checks

| Measurement | Seconds | Procedure |
| --- | ---: | --- |
| Batched, cache enabled | 66.87 | warm-up, mean of 2 timed runs |
| Batched, cache disabled | 929.57 | 1 timed run, no warm-up |
| Sequential, cache enabled | 76.89 | warm-up, mean of 2 timed runs |

The notebook reports **13.90x** cache speedup and **1.15x** batching speedup. These are historical rounded observations for this workload, not general hardware-independent guarantees. Model loading is excluded; chat formatting, tokenization, decoding loops and text decoding are included. The batching comparison reuses the cache-enabled batch timing instead of performing a fresh batch measurement. [original_timings.csv](results/benchmarks/original_timings.csv) transcribes the saved outputs and records source cells.

All four batched greedy strings match one-by-one generation. Maximum first-step logit differences range from 0 to about 2.12e-5, with matching argmax tokens. Cached and uncached greedy strings match for a 20-new-token check. Temperature examples demonstrate output variation, but some saved responses contain factual errors, and some responses hit the length cap mid-sentence. Decoder consistency is distinct from answer quality.

## Reproduce

Install `../requirements/inference.txt` using the root instructions, select a Python kernel, and run the notebook from its `notebooks/` directory. Model/tokenizer downloads require initial network access and local disk space; weights are not included. Keep the model on CPU in float32 to retain the experiment setup. The uncached timing alone took about 15.5 minutes in the saved run.

From `02_transformer_inference/`, optional module use is:

```python
from src.generation import load_model, decode_batch
from src.benchmarking import timeit
load_model()
responses = decode_batch(["What is gravity?"])
```

The original kernel records Python 3.13.11. Exact PyTorch/Transformers versions, CPU model, thread settings, operating-system build and Hugging Face model revision were not recorded. The root environment is a convenience Python 3.11 environment, not a verified reconstruction of that historical runtime. No GPU variant or corrected experiment is included.

Benchmark limitations include asymmetric warm-up/repetition, no timing variance or token-throughput report, a four-prompt workload and retained completed rows. [Known issues](../docs/known_issues.md) records these and edge cases without changing the original implementation. The existing [task-3 submission PDF](../docs/original_inference_task3.pdf) is archived unchanged; no task-3 or RLHF work was started during this organization.
