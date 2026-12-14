# Glossary

| Term | Simple meaning |
|---|---|
| Weights / parameters | The adjustable knobs of a model |
| Loss | One number saying how wrong a prediction was |
| Gradient | Which way, and how much, to change each weight |
| Gradient descent | Repeatedly nudging the weights against the gradient |
| Learning rate | Size of each nudge |
| Backpropagation | Chain-rule method for computing all the gradients |
| Cross-entropy | Loss for next-token prediction: -log(prob of the correct token) |
| Token | A piece of text (word, subword, or byte) |
| Vocabulary | The fixed list of tokens a model knows |
| BPE | Tokenizer that repeatedly merges the most frequent pair |
| OOV | Out-of-vocabulary: a word the system has no entry for |
| Embedding | A vector (list of numbers) that represents meaning |
| CBOW | Continuous Bag of Words: predict the middle word from neighbours |
| Skip-gram | Predict the neighbours from the middle word |
| GloVe | Global Vectors: embeddings learned from co-occurrence counts |
| Cosine similarity | How much two vectors point the same way (1 same, 0 unrelated) |
| RNN | Model that reads one token at a time with a running memory |
| Vanishing gradient | Gradients shrink over many steps, so early inputs are forgotten |
| LSTM | RNN with forget, input and output gates |
| Transformer | Architecture built on attention, processes all tokens in parallel |
| Positional encoding | Position signal added so the model knows word order |
| Attention | Each token gathers information from other tokens, weighted by relevance |
| Query / Key / Value | What I am looking for / what I offer / what I pass on |
| Softmax | Turns scores into probabilities that sum to 1 |
| Multi-head attention | Several attention passes in parallel, each learning different relationships |
| Causal mask | Blocks attention to future tokens |
| Logits | Raw scores for every vocabulary token before softmax |
| Greedy decoding | Always pick the top token |
| Top-k | Sample from the k most likely tokens |
| Top-p (nucleus) | Sample from the smallest set reaching cumulative probability p |
| Temperature | Sharpens (low) or flattens (high) the distribution |
| Context window | Max tokens the model can see at once |
| Prefill | Processing the whole prompt in parallel before generating |
| Decode | Generating one token at a time |
| TTFT | Time to first token |
| KV cache | Saved Keys and Values of past tokens, reused at every step |
| GQA / MQA | Query heads share fewer K/V heads to shrink the cache |
| PagedAttention | Allocating the KV cache in small pages on demand (vLLM) |
| Quantization | Storing numbers with fewer bits to save memory |
| Hallucination | Fluent but false or unsupported output |
| RAG | Retrieve relevant documents, then generate an answer grounded in them |
