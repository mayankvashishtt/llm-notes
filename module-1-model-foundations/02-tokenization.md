# 02. Tokenization: From Text to Token IDs

## Why we need it

Computers only work with numbers. Before a model can read "hello world", the text has to become a list of integers.

Tokenization does **two things**:

1. **Split** text into pieces called **tokens**: `"hello world"` → `["hello", " world"]`
2. **Look up** each piece's ID in the vocabulary: → `[31373, 995]` (GPT-2 IDs)

The output of tokenization is **numbers (token IDs)**. These IDs are just roll numbers: they carry no meaning by themselves. Giving them meaning is the job of embeddings (next topic).

## The vocabulary

- A fixed list of word pieces, each with its own ID. Like a dictionary where every piece has a roll number.
- GPT-2 has **50,257** tokens. Newer models use roughly 100k to 200k.
- Nobody writes it by hand. An algorithm scans a large amount of text and keeps the most useful pieces.

## Why not whole words or single letters?

| Option | Problem |
|---|---|
| Whole words | Vocabulary becomes huge; any unseen word (typo, slang, new name) is unknown |
| Single characters | Sequences become very long, so attention is slower and costlier |
| **Subwords** (what everyone uses) | Common words stay whole, rare words are split into known pieces. Nothing is ever unknown |

## BPE (Byte Pair Encoding), step by step

Training the tokenizer:

1. Start with every single character as a token.
2. Count every adjacent pair in the training text.
3. Merge the most frequent pair into a new token and add it to the vocabulary.
4. Repeat until the vocabulary reaches the target size.

Worked example, text = `"low lower lowest"`:

- Start: `l o w`, `l o w e r`, `l o w e s t`
- `l`+`o` appears 3 times → merge into `lo`
- `lo`+`w` appears 3 times → merge into `low`
- ...continue

Applying it to new text: split using the learned merges, in the order they were learned. `"lowest"` → `["low", "est"]`.

Second example: in `"ha ha ha hi"`, the pair `h`+`a` appears 3 times, so `ha` is merged first.

**Byte-level BPE** (GPT-2 onward) starts from the 256 possible bytes instead of characters, so any text in any language, including emojis, can always be encoded.

## Other subword tokenizers

| Tokenizer | Used by | Idea |
|---|---|---|
| **BPE** | GPT family, Llama | Merge the most frequent pairs |
| **WordPiece** | BERT | Merge the pair that most increases the likelihood of the data |
| **Unigram (SentencePiece)** | T5 and other Google models | Start big, prune the pieces that matter least |

**SentencePiece** is a library that treats the input as a raw stream (spaces included, shown as `▁`), so it works for languages without spaces between words. It can run BPE or Unigram.

All of them share one idea: **split into common pieces so rare words never break the model.**

## Consequences you should know

- **Strawberry problem**: "how many r's in strawberry?" was hard because the model sees chunks like `["str", "aw", "berry"]`, not letters.
- **Cost and context are counted in tokens, not words.** In English, 1 token ≈ 0.75 words (about 4 characters).
- **Non-English text often costs more tokens** (Hindi, for example, can take several times more tokens than the same sentence in English), so it is slower and pricier.
- **Arithmetic is awkward**: numbers like `12345` may be split into odd chunks.
- **Leading spaces matter**: `" world"` and `"world"` are different tokens.

## Interview-style checks

- *What does tokenization output?* Integer token IDs.
- *Why subword tokenization?* Bounded vocabulary, no unknown words, reasonably short sequences.
- *Implement BPE training*: count pairs, merge the most frequent, repeat; keep the merge order for encoding.
