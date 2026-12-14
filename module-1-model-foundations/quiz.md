# Module 1 Quiz

Try each one out loud, then open the answer.

**1. You raise the learning rate a lot to train faster, and the loss starts jumping up and down instead of falling. Why?**

<details><summary>Answer</summary>
The steps are too big, so every update overshoots the minimum (like swinging your aim from far left to far right). Lower the learning rate or use warm-up and decay.
</details>

**2. Why do models use subword tokenization (like BPE) instead of whole words?**

<details><summary>Answer</summary>
The vocabulary stays a fixed, manageable size and no word is ever unknown: rare or new words are split into known pieces, while common words stay as single tokens.
</details>

**3. "bank" gets the same embedding in "river bank" and "money bank". Which step makes them different, and how?**

<details><summary>Answer</summary>
Attention. "bank" uses its Query to score every other token's Key, softmax turns the scores into weights, and it mixes in their Values. In the first sentence it mostly mixes in "river", in the second "money".
</details>

**4. You are building a code generator. Which temperature do you pick, and why?**

<details><summary>Answer</summary>
Low (around 0 to 0.2). Code needs the most likely, precise token; one random low-probability pick can introduce a bug.
</details>

**5. Why is the first token of a reply slow while the rest stream fast, and what is the memory cost of that speed?**

<details><summary>Answer</summary>
Prefill processes the whole prompt and builds the KV cache, so the first token waits for that. After it, each new token only computes its own Q/K/V and reuses the cached K and V. The cost is GPU memory: the KV cache grows with every token (about 0.5 MB per token for Llama 2 7B in FP16).
</details>
