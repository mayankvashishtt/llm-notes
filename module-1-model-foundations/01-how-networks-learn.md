# 01. How a Network Learns: Loss and Gradient Descent

## The analogy: throwing paper into a dustbin

You throw a paper ball at a dustbin and it lands too far left. Next throw you aim a bit right. If you missed by a lot, you correct a lot. If you missed by a little, you correct a little. Repeat until it goes in.

That loop is exactly how every neural network, including GPT, learns.

| Dustbin game | Neural network |
|---|---|
| Your aim | **Weights** (the knobs) |
| How far you missed | **Loss** |
| "Go right, a little" | **Gradient** |
| How big your correction is | **Learning rate** |
| Throw, check, adjust, repeat | **Gradient descent** |

## Core definitions

- **Model**: a function with millions or billions of adjustable numbers. Input goes in, prediction comes out.
- **Weights (parameters)**: the adjustable numbers. GPT-2 small has about 124 million; modern frontier models have hundreds of billions.
- **Loss**: one number that says how wrong the prediction was. Lower is better. Zero would mean perfect.
- **Gradient**: for every weight, the direction and size of change that would increase the loss fastest. We move the opposite way. It is only the *advice*, no action.
- **Gradient descent**: the *process* of repeatedly following that advice. Gradient is the GPS saying "turn right"; gradient descent is actually driving home.
- **Learning rate (η)**: how big each step is.

## The training loop (4 steps)

1. **Forward pass (guess)**: run the input through the model and get a prediction.
2. **Compute loss (check)**: compare the prediction to the correct answer.
3. **Backward pass (gradient)**: use backpropagation (the chain rule from calculus) to compute the gradient of the loss with respect to every weight.
4. **Update (adjust)**: `w_new = w_old - learning_rate * gradient`

Repeat millions of times. The learning rate is used in step 4.

## The learning rate trade-off

| Learning rate | What happens | Dustbin version |
|---|---|---|
| Too high | Overshoots, bounces around, may diverge (loss explodes) | Swing your aim so hard you go left, right, left forever |
| Too low | Converges, but extremely slowly; can get stuck | Fix your aim by 1 mm per throw |
| Just right | Steady decrease in loss | Sensible corrections |

In practice people use **schedules**: a short warm-up (start small, ramp up), then slowly decay the learning rate as training progresses. Optimizers like **Adam / AdamW** adapt the step size per weight automatically.

## Loss for language models

For next-token prediction the loss is **cross-entropy**: `loss = -log(probability the model gave to the correct next token)`.

- Model gave the right token 90% → loss = -log(0.9) ≈ 0.105 (small, good)
- Model gave the right token 1% → loss = -log(0.01) ≈ 4.6 (big, bad)

So the model is pushed to put high probability on the true next word.

## Variants worth knowing

- **Batch gradient descent**: compute the gradient on all data before one step. Accurate but impossibly slow for big data.
- **Stochastic gradient descent (SGD)**: one example per step. Fast but noisy.
- **Mini-batch gradient descent**: a batch of examples per step (what everyone actually does).
- **Epoch**: one full pass through the training data.

## Interview-style checks

- *Why can't the learning rate just be very large to train faster?* It overshoots the minimum and the loss can oscillate or diverge.
- *What is the difference between the gradient and gradient descent?* The gradient is the direction of steepest increase of the loss at one point; gradient descent is the iterative algorithm that steps against it.
- *Where is the learning rate applied?* In the weight update step.
