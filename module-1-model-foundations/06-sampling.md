# 06. Next-Token Prediction and Sampling

## What the model actually outputs

After the last layer, the model produces a score (**logit**) for every token in the vocabulary. Softmax turns these into a probability distribution:

"I love eating ___"

| token | probability |
|---|---|
| pizza | 40% |
| biryani | 30% |
| pasta | 20% |
| ... | ... |
| shoes | 0.01% |

Then a **decoding strategy** picks one token, appends it to the text, and the whole thing repeats. This is **autoregressive generation**: one token at a time, each new token conditioned on everything before it.

## Strategies

### Greedy decoding
- Always pick the highest-probability token.
- Deterministic: same input → same output (pizza, pizza, pizza).
- Safe but repetitive and robotic; it can get stuck in loops.

### Sampling
- Spin a weighted lucky wheel: pizza gets 40% of the wheel, biryani 30%, and so on.
- Over 10 runs: about 4 pizza, 3 biryani, 2 pasta. More natural and varied.
- Risk: the long tail. "shoes" still has a tiny slice and, across millions of requests, it *will* get picked → nonsense.

### Top-k
- Keep only the **k most likely tokens**, renormalize, then sample.
- k = 3 → only pizza, biryani, pasta remain.
- Weakness: k is fixed. When the model is very sure, k = 50 still lets in junk; when it is unsure, k = 3 may cut good options.

### Top-p (nucleus sampling)
- Keep the smallest set of top tokens whose probabilities add up to at least **p** (e.g. 0.9).
- pizza 40 + biryani 30 + pasta 20 = 90 → stop.
- **Adapts**: if pizza alone is 95%, top-p = 0.9 keeps just pizza. If the model is unsure, it keeps many.

### Temperature
Divide the logits by T before softmax: `p_i = softmax(logit_i / T)`.

| Temperature | pizza | biryani | pasta | Behaviour |
|---|---|---|---|---|
| Low (0.2) | 90% | 8% | 2% | Safe, focused, repetitive |
| 1.0 | 40% | 30% | 20% | The model's raw distribution |
| High (1.5) | 30% | 28% | 25% | Creative, random, more mistakes |

(The numbers are illustrative.) Temperature 0 is treated as greedy.

**Rule of thumb**: code, extraction, maths → low temperature (one wrong token = a bug). Poems, brainstorming → higher temperature.

### Other knobs you will see
- **Repetition / frequency / presence penalties**: lower the score of tokens that already appeared.
- **Min-p**: drop tokens whose probability is below a fraction of the top token's probability.
- **Beam search**: keep several candidate sequences and pick the best overall. Common in translation, rarely used for chat.
- **Stop sequences** and **max tokens**: when to stop generating.
- **Seed**: fixes the randomness so sampling can be reproduced.

Order in most libraries: logits → penalties → temperature → top-k / top-p → sample.

## Interview-style checks

- *Why does greedy decoding produce repetitive text?* It always takes the single most likely path, which often loops.
- *Top-k vs top-p?* Top-k keeps a fixed count; top-p keeps a variable count based on cumulative probability, so it adapts to the model's confidence.
- *What does temperature do mathematically?* Scales logits before softmax; T < 1 sharpens the distribution, T > 1 flattens it.
- *Is temperature 0 fully deterministic?* In theory yes; in practice small numeric differences on GPUs (batching, floating point) can still change outputs.
