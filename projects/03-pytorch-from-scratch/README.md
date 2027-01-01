# Transformer from primitives, then made faster

A decoder-only transformer written from matrix operations — no `nn.Transformer`, no
`nn.MultiheadAttention`, no HuggingFace — trained to convergence, then profiled and
optimised with every change measured.

The point is not that a small GPT can be built. Thousands of people have followed that
tutorial. The point is what comes after it: **asserting the implementation is correct**, and
**measuring what each optimisation buys on the hardware you have**.

---

## 1. It trains

3.16M parameters, 4 layers, 4 heads, 256 embedding, 128 context, char-level
tiny-shakespeare. 1,200 steps, 6.8 minutes on 4 CPU threads (PyTorch 2.16.0).

![loss curve](figures/loss_curve.png)

| | step 0 | step 1200 |
|---|---|---|
| train | 4.183 | **2.015** |
| held-out | 4.176 | **2.090** |
| uniform floor `ln(65)` | 4.174 | — |

Starting at the uniform floor of 4.174 is not a coincidence — it is a test
(`test_untrained_loss_is_near_the_uniform_floor`). A correctly initialised model predicts
uniformly over the vocabulary before it has learned anything, and any other starting loss
means the output layer is mis-scaled. It is the cheapest initialisation bug detector there
is and it costs one assertion.

**The right-hand panel is the part I'd point at.** The generalisation gap is *negative* at
step 0, hovers around +0.03 through step 500, then climbs steadily to +0.075 and is still
climbing when the run ends. That model is beginning to memorise. A run reported at "val
loss 2.09" with no gap curve hides that.

Sample at 1,200 steps, temperature 0.8, top-k 40:

```
s lant cors?

DUPIONT:
And a shis woist, shis tho buthou sthin of tit youere,
Thit so Menuredikes of youn thy she die him youn t
```

Not English. But it has learned the line structure, the all-caps speaker label followed by
a colon and a newline, plausible orthography, and word-length distribution. That is what
2.0 nats/char looks like, and saying so is more useful than implying the sample is better
than it is.

**Validation is a contiguous tail of the corpus, never a random split.** Randomly
splitting a character stream puts adjacent windows on both sides of the boundary — which
is [project 01](../01-leakage-audit/)'s leak wearing a different costume. It would make
the two curves track each other beautifully and mean nothing.

---

## 2. It's correct

Twelve tests. The three that matter:

**`test_manual_attention_matches_hand_computation`** — checks the mechanism against the
formula written out in the test itself, not against another library. If both the
implementation and the reference come from PyTorch, the test only proves consistency.

**`test_causality_future_tokens_cannot_change_the_past`** — perturb the final token and
assert every earlier logit is unchanged. This is the defining property of a causal model
and an off-by-one in the mask slice breaks it silently.

**`test_kv_cache_matches_full_forward`** — incremental decode with a cache must produce
logits numerically identical to recomputing the whole prefix. This is the one that earns
its place. A cache bug does not raise: it makes generation faster and subtly wrong, which
is *indistinguishable from a successful optimisation* unless you assert equivalence. Same
argument as project 01 — the dangerous failures are the flattering ones.

Both attention implementations are kept side by side and asserted equivalent:

```python
attn_impl = "manual"   # explicit QK^T / sqrt(d), masked softmax, weighted sum of V
attn_impl = "sdpa"     # F.scaled_dot_product_attention
```

`manual` shows the mechanism. `sdpa` is what you ship. The benchmark measures exactly
what the swap costs or buys, which is the only reason to have an opinion about it.

---

## 3. The KV cache, measured

Without a cache, every decode step re-attends over the whole prefix: O(T²) total work to
emit T tokens. With one, each step attends once over the cached keys and values: O(T).

So the speedup **grows with context length**, which is why quoting it at a single
sequence length is close to meaningless.

![kv cache](figures/kv_cache.png)

| prefix length | no cache | cached | speedup |
|---|---|---|---|
| 16 | 0.20 s | 0.06 s | 3.5× |
| 64 | 0.28 s | 0.06 s | 4.7× |
| 128 | 0.42 s | 0.07 s | 6.2× |
| 256 | 0.70 s | 0.07 s | 9.5× |

64 generated tokens, best of 3, 4 CPU threads. The cached column is nearly flat while the
uncached column grows with the prefix.

---

## 4. The optimisations, on the same CPU with and without bf16 hardware

4 CPU threads on an Intel Xeon with AMX and AVX512-BF16, PyTorch 2.16.0. Batch 8, context
128, 4 layers, 256 embedding, 12 timed steps after 3 discarded, median. The last two columns
repeat the run with oneDNN capped below bf16 (`ONEDNN_MAX_CPU_ISA=AVX512_CORE`), so bf16 is
emulated.

| Configuration | native bf16, tok/s | vs baseline | emulated bf16, tok/s | vs baseline |
|---|---|---|---|---|
| baseline: manual attention, fp32 | 10,469 | 1.00× | 10,044 | 1.00× |
| `scaled_dot_product_attention` | 11,461 | 1.09× | 9,700 | 0.97× |
| SDPA + bf16 autocast | 16,304 | 1.56× | 3,094 | 0.31× |
| SDPA + bf16 + fused AdamW | 15,958 | 1.52× | 3,133 | 0.31× |
| SDPA + bf16 + `torch.compile` | 16,891 | 1.61× | 3,596 | 0.36× |

**bf16 is the whole story, and its sign depends on the hardware.** With native support it is
1.56× faster. Emulated, on the same machine, it is 3.2× slower: autocast still inserts every
cast, and the arithmetic is no faster. Check for support before turning it on.

**Nothing else here is established.** SDPA measured 1.09× in one run and 0.97× in the other,
where nothing relevant to fp32 should have changed much. In repeated runs the bf16 row ranged
from 1.46× to 1.93× and the fused AdamW row from 1.52× to 2.18×. With 12 steps on a shared
machine, differences of that size are noise.

An earlier version of this page reported a single table from a different CPU, and a result
file that the benchmark script had not written. Both have been replaced.

### Three ways to get these numbers wrong

- **Not discarding warmup.** The first iterations include allocator warmup, autotuning,
  and the whole `torch.compile` graph build. Including them makes compile look
  catastrophic and everything else look slow.
- **Not synchronising CUDA before timing.** Kernel launches are asynchronous, so without
  `torch.cuda.synchronize()` you are measuring how fast Python can queue work. Costless
  here since there is no GPU, and completely wrong the moment there is one.
- **Reporting the mean.** Throughput has a long right tail from scheduler noise. The mean
  reports your worst outliers; the median reports the machine. Both p50 and p95 are in
  the JSON.

### Peak memory is reported as null on CPU, deliberately

On CUDA, `max_memory_allocated` is resettable and gives a clean per-configuration number.
On CPU the cheap equivalent is max RSS, which is **monotonic over the process lifetime** —
so every row after the first would report the high-water mark of all preceding rows.

Reporting a number you know to be meaningless is worse than reporting no number, so it
returns null and this paragraph explains it. Doing it properly means one subprocess per
configuration, which is worth the complexity when memory is the question and not when
throughput is.

---

## Running it

```bash
uv sync --extra transformer
uv run --no-sync python -m mini_gpt.train          # about 7 min on 4 CPU threads
uv run --no-sync python -m mini_gpt.bench          # native bf16 column
ONEDNN_MAX_CPU_ISA=AVX512_CORE uv run --no-sync python -m mini_gpt.bench \
  --out projects/03-pytorch-from-scratch/results/bench_bf16_emulated.json
uv run --no-sync python -m mini_gpt.decode_bench   # KV cache sweep
uv run --no-sync python -m mini_gpt.figures
uv run --no-sync pytest tests/test_transformer.py
```

The corpus downloads tiny-shakespeare on first run and falls back to a deterministic
synthetic grammar if there is no network, so a fresh clone and CI both work offline.
Everything here runs on CPU. Timings depend on the machine; the training curve reproduced to
four decimals on a second machine and PyTorch version.
