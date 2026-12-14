# 07. Context Windows, Prefill and the KV Cache

## Context window

The maximum number of tokens the model can see at once, like a notebook with a fixed number of pages.

- GPT-2: 1,024 tokens
- Modern models: 100k to 1M+ tokens

Everything must fit inside it: system prompt, your messages, the model's replies, files, tool results. When a long chat overflows, the oldest content is **cut off or summarized**, which is why chatbots "forget" early messages.

## Why there is a limit: quadratic cost

Each token attends to every other token:

- 10 tokens → 10 × 10 = 100 scores
- 1,000 tokens → 1,000,000 scores

10× more tokens = 100× more attention work. This is **O(n²)** cost. Memory and compute both grow fast with length, so long context is expensive. Research such as FlashAttention (memory-efficient exact attention) and sliding-window attention exists to tame this.

Models also often get worse at using information buried in the middle of very long inputs ("lost in the middle").

## Two phases of generation

| Phase | What happens | Feels like |
|---|---|---|
| **Prefill** | The whole prompt is processed in parallel, in one go | The pause before the first token appears (**time to first token, TTFT**) |
| **Decode** | Tokens are generated one at a time, each looking back at all earlier tokens | The streaming text (**time per output token**) |

Prefill is **compute-bound** (lots of parallel maths). Decode is **memory-bandwidth-bound** (for each tiny step, all the weights and the cache must be read from memory).

## The KV cache

Analogy: writing an essay. Re-reading the whole essay before every new sentence is slow. Keeping short notes of each sentence and glancing at them is fast.

When generating token 101, the Keys and Values of tokens 1 to 100 have **not changed**. So instead of recomputing them, the model **saves them** and only computes Q, K, V for the new token.

- Holds K and V for **every token in the context**: your prompt (written during prefill) and the model's own output (one entry added per generated token).
- Queries are not cached; each new token only needs its own query.
- Without the cache, generating n tokens would cost O(n²) recomputation; with it, each step is linear in the context length.

## How it is stored

For **every token**, in **every layer**, for **every KV head**, the model stores one **K vector** and one **V vector**, in **GPU memory (VRAM)**.

Building it up:
- "I love pizza" = 3 tokens × 2 (K and V) = 6 notes
- with 32 layers: 6 × 32 = 192 notes
- each note is a vector (in total 4,096 numbers per layer across the heads)

**Size formula**:

```
KV bytes per token = 2 (K and V) × layers × kv_heads × head_dim × bytes_per_number
```

**Worked example, Llama 2 7B** (32 layers, 32 heads × 128 dim = 4,096, FP16 = 2 bytes):

- per token: 2 × 32 × 4,096 × 2 bytes = 524,288 bytes ≈ **0.5 MB**
- 4,000-token chat ≈ **2 GB**
- 80 GB GPU: about 14 GB goes to the model weights, so roughly 66 GB / 2 GB ≈ **33 concurrent chats** of that length

So the KV cache, not the model, often decides how many users one GPU can serve.

## Tricks to shrink it

### 1. GQA (Grouped-Query Attention) and MQA
- Normal multi-head: 32 heads, each with its own K and V (32 notebooks).
- **GQA**: groups of query heads share one K/V head. 32 query heads with 8 KV heads → cache **4× smaller**. Used in Llama 2 70B, Llama 3, Mistral.
- **MQA (Multi-Query Attention)**: all heads share a single K/V head. Smallest cache, small quality drop.
- Each head still asks its own question (Q); only the notes (K, V) are shared.

### 2. KV cache quantization
- Store each number in fewer bytes: FP16 (2 bytes) → FP8/INT8 (1 byte) halves the cache; 4-bit quarters it.
- Small accuracy loss, often unnoticeable at 8-bit.

### 3. PagedAttention (vLLM)
- Old way: reserve memory for the **maximum** possible length up front, like booking a 100-seat bus for 5 friends. Lots of wasted space.
- PagedAttention: allocate memory in **small fixed-size blocks (pages)** only as the sequence grows, like an operating system's virtual memory. Freed pages return to the pool.
- Also lets requests that share the same prompt prefix **share pages**.
- Result: far less waste and roughly 2 to 4× more throughput reported by vLLM.

### Others to know
- **Sliding-window attention**: only keep the last W tokens in the cache (Mistral 7B).
- **Prefix / prompt caching**: reuse the KV cache of a repeated system prompt across requests (Module 2).
- **Offloading**: move older cache entries to CPU memory.
- **Multi-head Latent Attention (MLA, DeepSeek)**: compresses K and V into a small latent vector.

## Interview-style checks

- *Why is the first token slow but the rest fast?* Prefill processes the whole prompt and builds the cache; after that each step adds only one token.
- *What does the KV cache store and why not Q?* K and V of past tokens, which never change; Q is only needed for the current token.
- *Compute the KV cache size for a model*: use the formula above.
- *How does GQA reduce memory?* Fewer K/V heads → fewer vectors stored per token.
