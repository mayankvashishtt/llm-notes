# 03. Embeddings: From Token IDs to Vectors

## The idea

Token IDs are roll numbers with no meaning: "cat" = 9246, "dog" = 3290 says nothing about cats being similar to dogs.

An **embedding** gives each token a **profile made of numbers** (a vector) that captures its meaning.

| | is a pet? | is alive? | has wheels? |
|---|---|---|---|
| cat | 0.9 | 1.0 | 0.0 |
| dog | 0.9 | 1.0 | 0.0 |
| car | 0.0 | 0.0 | 1.0 |
| truck | 0.0 | 0.0 | 1.0 |

Real models do not use named traits like these. They learn hundreds to thousands of unnamed dimensions (768 in GPT-2 small, 4,096 in Llama 2 7B).

**Key rule: similar meaning → vectors close together.**

Vector arithmetic works on meaning:
- `king - man + woman ≈ queen`
- `Paris - France + India ≈ New Delhi`

## Where embeddings sit in the pipeline

```
text -> tokens -> IDs -> EMBEDDING (lookup) -> attention (adds context) -> ...
```

- **Embedding** = a lookup. "bank" always gets the same starting vector, whatever the sentence.
- **Attention** = mixing in context. That is where "river bank" and "money bank" become different.

## The 7 things to know

### 1. Word2Vec (Google, 2013)

- Idea: *"You know a word by the company it keeps."*
- It slides a window over text and trains a tiny network on a fill-in-the-blank game: "I drink hot ___ every morning".
- **CBOW (Continuous Bag of Words)**: neighbours → predict the middle word. "Bag" means word order inside the window is ignored; "continuous" means words are dense vectors.
- **Skip-gram**: middle word → predict the neighbours.
- Coffee, tea and milk fill the same blanks, so they end up with similar vectors. Nobody told it they are drinks.
- Weakness: **one fixed vector per word** ("bank" means one thing), and unknown words get no vector.

### 2. GloVe (Stanford, 2014): Global Vectors

- Same goal, different route: **count first, then learn**.
- Builds a giant co-occurrence table across the *whole* corpus (how often word A appears near word B), then compresses that table into small vectors.

| | drink | hot | drive | fast |
|---|---|---|---|---|
| coffee | 1 | 1 | 0 | 0 |
| tea | 1 | 1 | 0 | 0 |
| car | 0 | 0 | 1 | 1 |

- Identical rows → similar vectors.
- **Word2Vec learns while reading, window by window. GloVe counts everything first, then learns from the table.**
- Same weakness: one meaning per word.

### 3. FastText (Facebook, 2016)

- Like Word2Vec, but also learns vectors for **character n-grams** (3 to 6 letter chunks): "unbelievably" → `unb, nbe, bel, ...`
- A word's vector = the sum of its pieces' vectors.
- Solves the **OOV (out-of-vocabulary) problem**: a new word like "unbelievablyyy" still gets a sensible vector.
- Similar spirit to BPE (subword pieces), but FastText chunks overlap and it is an embedding method, not a tokenizer.

Word2Vec, GloVe and FastText are **trained separately**. Older models such as LSTMs borrowed their ready-made vectors.

### 4. Embedding layer (GPT, Llama, Claude)

- A big table inside the model: one row per token ID (like an Excel sheet with 50,000 rows).
- Shape: `vocab_size × d_model`, for example `50,257 × 768` for GPT-2 small.
- Looking up a token = grabbing its row.
- On day 1 the table is **random numbers**. It is trained **together with the whole model** by gradient descent, the same throw-check-adjust loop.
- Many models reuse the same table at the output to turn vectors back into token scores (**weight tying**).

### 5. Contextual embeddings (ELMo, BERT, 2018)

- Take the vector *after* attention layers, so the same word gets a different vector in different sentences.
- "I ate an apple" vs "I bought an Apple iPhone" → different vectors.
- This is what fixes the "bank" problem.

### 6. Sentence embeddings (Sentence-BERT, MiniLM, OpenAI text-embedding)

- One vector for a **whole sentence or paragraph**.
- "How do I reset my password?" and "I forgot my login, help!" share no keywords but get close vectors.
- Uses: **semantic search**, **RAG** (finding the right document before answering), duplicate detection, recommendations, clustering, cross-language matching.
- Each model's vectors are private to it: never compare vectors from two different embedding models.

### 7. Cosine similarity

- Measures how much two vectors **point the same way**:
  `cos(A, B) = (A · B) / (|A| × |B|)`
- `1` = same direction (same meaning), `0` = unrelated, `-1` = opposite.
- Direction carries meaning; length does not, which is why cosine is preferred over raw distance for text.
- If vectors are normalized to length 1, cosine similarity equals the plain dot product (cheaper).

## Every model has its own embeddings

GPT's vector for "cat" means nothing to Llama. Each model learns its own private table, just as two people would write two different private dictionaries.

## Interview-style checks

- *Why can't Word2Vec tell the two "bank"s apart, while BERT can?* Word2Vec stores one static vector per word; BERT's vectors come after attention, so they depend on context.
- *How is an embedding layer trained?* Starts random, updated by backpropagation together with the rest of the network.
- *Why cosine similarity instead of Euclidean distance?* It compares direction (meaning) and ignores magnitude.
