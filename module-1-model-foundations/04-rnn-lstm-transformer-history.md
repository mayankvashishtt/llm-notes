# 04. RNN, LSTM and the Road to the Transformer

RNN, LSTM and Transformer are **models (architectures)**, not embedding techniques. All of them take embeddings as input.

- Embedding = turning words into numbers
- RNN / LSTM / Transformer = the "brain" that processes those numbers

## RNN (Recurrent Neural Network)

- Reads a sentence **one word at a time**, left to right, carrying a **hidden state** (a memory note) that is updated after each word:
  `h_t = f(W·x_t + U·h_(t-1))`
- Example: "I grew up in France so I speak ___". The answer "French" depends on "France", six words back.

**Problem: the memory fades.** The note is rewritten at every step, so early words get diluted:

- after "France": note = "France!!"
- after "so": note = "France!"
- after "I speak": note = "France...?"

This is the **vanishing gradient problem**: during training, the gradient is multiplied through many steps and shrinks towards zero, so the network cannot learn long-range links. (The opposite, gradients blowing up, is the exploding gradient problem, usually handled with gradient clipping.)

## LSTM (Long Short-Term Memory, 1997)

An RNN with a separate **cell state** (a long-term memory lane) and three **gates**, like bouncers deciding what gets in and out:

| Gate | Job | Example |
|---|---|---|
| **Forget gate** | Throw away what is no longer useful | drop "so", "I" |
| **Input gate** | Decide what new information to store | store "France" |
| **Output gate** | Decide what to reveal right now | at "speak" → use France → "French" |

Because information can flow along the cell state with little change, it survives much longer. LSTMs powered Google Translate, Siri and similar systems until about 2016. **GRU** (2014) is a simpler two-gate variant.

**Remaining problem: it is slow.** Word 100 must wait for words 1 to 99, so training cannot be parallelized across the sequence on GPUs.

## 2014: attention is born as a helper for RNNs

Translation used an **encoder-decoder** pair of RNNs: the encoder read the English sentence and squeezed all of it into **one fixed-size vector**, and the decoder wrote the French from that vector. Long sentences got crushed in the squeeze (the **bottleneck**).

Bahdanau, Cho and Bengio (2014) let the decoder **look back at all the encoder's word states** at every step and weight the most relevant ones.

Analogy: translating a long paragraph from memory vs. with the paragraph in front of you. With it in front of you, your eyes go to the matching English word while you write each Hindi word. That is attention.

## Why attention was not used alone until 2017

- People believed reading word by word (recurrence) was needed to understand **word order**.
- Attention on its own sees words as a jumbled bag: "dog bites man" = "man bites dog".

## 2017: the Transformer ("Attention Is All You Need", Vaswani et al., Google)

The insight: if attention can see every word anyway, **remove the RNN entirely**.

- **Self-attention**: every word attends directly to every other word, so nothing fades with distance.
- **Positional encoding**: add a position signal (a "seat number") to each word's embedding so order is not lost. The original paper used fixed sine/cosine patterns; modern LLMs mostly use **RoPE** (rotary position embeddings).
- **Fully parallel**: all positions are processed at once, which GPUs love. Training became far faster.

Attention is the **engine**; the Transformer is the **whole car** built around it (embeddings + positional encoding + stacked blocks of attention + feed-forward layers, with residual connections and layer normalization).

## Timeline

| Year | Milestone |
|---|---|
| 1986-1990 | RNNs |
| 1997 | LSTM |
| 2013 | Word2Vec |
| 2014 | Attention added to RNN translators (Bahdanau) |
| 2017 | Transformer |
| 2018 | GPT-1, BERT |
| 2019 | GPT-2 |
| 2020 | GPT-3 |
| 2022 | ChatGPT |

Story in one line: **RNN forgets → LSTM adds gates → attention lets it look back → Transformer drops the RNN and keeps attention + position.**

## Interview-style checks

- *Why did Transformers replace RNNs?* Parallel training, direct long-range connections, better scaling.
- *What does positional encoding solve?* Self-attention is order-blind; position signals restore word order.
- *What is the vanishing gradient problem?* Gradients shrink through many repeated multiplications, so early inputs barely influence learning.
