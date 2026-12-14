# LLM Notes

My notes from learning how large language models work, from first principles.
They follow the module order of the free [LLM Dojo](https://llmdojo.dev/) curriculum. Every topic is explained with a simple analogy first, then the real mechanics.

## Module 1: Model Foundations

| # | Topic | What you learn |
|---|---|---|
| 01 | [How a network learns](module-1-model-foundations/01-how-networks-learn.md) | weights, loss, gradient, gradient descent, learning rate |
| 02 | [Tokenization](module-1-model-foundations/02-tokenization.md) | tokens, vocabulary, BPE, WordPiece, SentencePiece |
| 03 | [Embeddings](module-1-model-foundations/03-embeddings.md) | Word2Vec, GloVe, FastText, embedding layer, contextual and sentence embeddings, cosine similarity |
| 04 | [RNN, LSTM and the road to the Transformer](module-1-model-foundations/04-rnn-lstm-transformer-history.md) | RNN, vanishing gradient, LSTM gates, 2014 attention, 2017 Transformer, positional encoding |
| 05 | [Attention](module-1-model-foundations/05-attention.md) | Query/Key/Value, softmax, multi-head, causal mask |
| 06 | [Next-token prediction and sampling](module-1-model-foundations/06-sampling.md) | greedy, sampling, top-k, top-p, temperature |
| 07 | [Context window, prefill and the KV cache](module-1-model-foundations/07-context-kv-cache.md) | context window, O(n²) cost, prefill vs decode, KV cache size, GQA/MQA, KV quantization, PagedAttention |
| 08 | [Hallucination](module-1-model-foundations/08-hallucination.md) | why models make things up, and how to reduce it |

Also see the [glossary](glossary.md) and the [Module 1 quiz](module-1-model-foundations/quiz.md).

## The whole pipeline in one line

```
text -> tokens -> token IDs -> embeddings (+ position) -> N x [attention + feed-forward] -> probabilities -> sample next token -> repeat
```

## Coming next

- Module 2: Inference and Model Optimization
- Module 3: Prompt and Context Engineering
- Module 4: Evaluation and Experimentation
- Module 5: Retrieval and Knowledge Systems (RAG)
- Module 6: Agents and Harness Engineering
- Module 7: Production AI Systems
