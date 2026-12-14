# 05. Attention: How Tokens Use Their Context

## The problem it solves

After the embedding lookup, "bank" has the **same vector** in "I sat on the river bank" and "I deposited money in the bank". Attention updates each token's vector by mixing in information from the other tokens, so the two "bank"s end up different.

`new bank ≈ mostly bank + a bit of "river"` → leans towards water.

## Query, Key, Value (Q/K/V)

YouTube analogy:

| | YouTube | Inside a sentence |
|---|---|---|
| **Query (Q)** | What you typed: "cricket highlights" | What this token is looking for ("am I water or money?") |
| **Key (K)** | Each video's title and tags | What each token offers ("I am about water") |
| **Value (V)** | The actual video you watch | The information a token passes on |

Every token produces all three, by multiplying its embedding by three learned matrices: `Q = x·W_Q`, `K = x·W_K`, `V = x·W_V`.

## The calculation, step by step

1. **Score**: compare the token's Query with every Key using a dot product. bank vs: river = high, sat = low, I = low.
2. **Scale**: divide by `√d_k` (the key dimension) so scores do not get too large and make softmax too peaky.
3. **Softmax**: turn scores into percentages that add up to 100%. river 90%, sat 5%, I 5%.
4. **Weighted mix**: new vector = 0.90 × V_river + 0.05 × V_sat + 0.05 × V_I.

The full formula:

```
Attention(Q, K, V) = softmax(Q · K^T / √d_k) · V
```

Friends analogy: you are unsure what to wear and ask three friends. You trust the one who knows the event 90%, the others 5% each. Your decision mostly follows the trusted friend. You = the token, friends = other tokens, trust = softmax(Q·K), their advice = V.

## Multi-head attention

One attention pass can only focus on one kind of relationship. So the model runs **many in parallel** (12 heads in GPT-2 small, 32+ in larger models). Each **head** has its own W_Q, W_K, W_V and learns to look for something different, for example:

- one head tracks grammar (subject and verb)
- one disambiguates meaning (water or money)
- one resolves references (who does "he" refer to)

The heads' outputs are concatenated and projected back to the model dimension. Like asking different friends about camera, battery and price instead of asking one friend about everything.

## Causal mask (no peeking)

GPT is trained to predict the next word. If, while predicting the word after "I love eating", it could see "pizza", it would simply copy it and learn nothing.

The **causal mask** blocks attention to future positions (their scores are set to -∞ before softmax, so they get 0%):

| token | can see |
|---|---|
| I | I |
| love | I, love |
| eating | I, love, eating |
| pizza | I, love, eating, pizza |

- **GPT (decoder-only)**: causal mask, so it reads left to right. Good at *generating*.
- **BERT (encoder-only)**: no causal mask, so it sees both sides. Good at *understanding* (classification, search).

## Positional encoding

Attention by itself ignores word order, so a position signal is added to each token. See [04](04-rnn-lstm-transformer-history.md).

## Self-attention vs cross-attention

- **Self-attention**: Q, K and V all come from the same sequence (what GPT uses).
- **Cross-attention**: Q comes from one sequence and K, V from another (for example a translator's decoder attending to the source sentence, or image-to-text models).

## Inside one Transformer block

```
x -> LayerNorm -> Multi-head attention -> + x (residual)
  -> LayerNorm -> Feed-forward network -> + (residual)
```

Attention lets tokens **share information**; the feed-forward network then **processes** each token on its own. Stack this block N times (12 in GPT-2 small, 32 in Llama 2 7B).

## Cost

Every token attends to every other token: n tokens → n² scores. 1,000 tokens = 1,000,000 scores. See [07](07-context-kv-cache.md).

## Interview-style checks

- *Why divide by √d_k?* Dot products grow with dimension; without scaling, softmax saturates and gradients vanish.
- *What is the purpose of multiple heads?* To attend to different kinds of relationships in different subspaces at once.
- *How is the causal mask implemented?* Set the scores of future positions to -∞ before softmax.
- *Implement batched causal multi-head attention*: project to Q/K/V, reshape to (batch, heads, seq, d_head), compute scaled scores, apply the mask, softmax, multiply by V, merge heads, output projection.
