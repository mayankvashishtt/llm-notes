# 08. Hallucination and the Limits of Next-Token Prediction

## What it is

A **hallucination** is fluent, confident output that is false or unsupported.

Try: "The 5th Prime Minister of Bhutan's favourite cricket team was ___". "Mumbai Indians" sounds perfectly natural, yet it is made up. That is a hallucination.

## Why it happens

1. **The objective is plausibility, not truth.** The model is trained to predict the most *likely-sounding* next token. A fluent wrong answer and a fluent right answer look similar to that objective.
2. **The internet rarely says "I don't know".** People post answers, not admissions of ignorance, so answering is what the model learned as normal.
3. **Training rewards guessing.** Like an exam with no negative marking: a blank scores 0 for sure, a guess might score. Benchmarks that only grade correctness push models to always guess.
4. **Knowledge is compressed and blurry.** Facts seen rarely in training (obscure people, exact numbers, citations, URLs) are stored weakly and get reconstructed incorrectly.
5. **Knowledge cutoff.** The model knows nothing after its training data ends, but may still answer about later events.
6. **Sampling randomness.** Higher temperature can pick lower-probability, wrong tokens.
7. **Snowballing.** Once a wrong token is generated, later tokens build on it to stay consistent.

## Types

- **Factual**: wrong facts, dates, numbers, fake citations or URLs.
- **Faithfulness (intrinsic)**: contradicts the document it was given.
- **Extrinsic**: adds claims that the given source does not support.
- **Reasoning**: confident but wrong steps in maths or logic.

## How to reduce it

| Technique | How it helps |
|---|---|
| **RAG (retrieval-augmented generation)** | Give the model real documents to read first and ask it to answer only from them (Module 5) |
| **Low temperature** | Fewer wild, low-probability picks |
| **Allow "I don't know"** | Prompt it and train it to abstain when unsure; reward calibrated uncertainty |
| **Ask for citations / quotes** | Answers must point to the source text, which can be checked |
| **Tools** | Calculator, code execution, search instead of guessing |
| **Verification** | A second pass or another model checks the claims against sources |
| **Post-training (RLHF and similar)** | Penalize confident wrong answers more than abstaining |
| **Evaluation** | Measure hallucination rates on your own data (Module 4) |

None of these makes it zero. Design systems assuming the model can be confidently wrong.

## Interview-style checks

- *Why do LLMs hallucinate?* Next-token prediction optimizes plausibility; training data and grading reward answering over abstaining; rare facts are weakly stored.
- *How would you reduce hallucinations in a production chatbot?* Grounding with RAG, citations, abstention, low temperature, tool use, automated checks and evals.
- *Is hallucination a bug that will be fully fixed?* It can be reduced a lot, but it is a property of probabilistic generation, so systems still need verification.
