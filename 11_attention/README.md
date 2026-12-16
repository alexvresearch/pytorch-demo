# 11 · Attention

The idea behind ChatGPT and every other modern language model. It comes down
to a few lines of matrix math.

## The big idea

In "the cat sat because **it** was tired", understanding "it" means looking back at
"cat". **Attention** lets every token look at other tokens and choose which matter.

Each token produces three vectors:

- **Query**: what am I looking for?
- **Key**: what do I contain?
- **Value**: what will I share if you pick me?

```
scores  = Q @ Kᵀ / √d        how well does each query match each key?
weights = softmax(scores)    turn each row into percentages
output  = weights @ V        blend the values using those percentages
```

A language model predicts the **next** token, so it must not see the future. A
**causal mask** sets the scores for later tokens to minus infinity, which softmax
turns into exactly 0%.

## Run it

```bash
python 11_attention/attention.py
```

## What you should be able to do after this

- Write attention from memory and state the shape at each step.
- Explain what the causal mask prevents.

## Exercises

1. Remove the `/ √d` and set `d = 512`. What happens to the weights?
2. Without a mask, shuffle the input tokens. How does the output change? (This is why
   lesson 12 needs position information.)
3. Change the last token and check that earlier outputs stay the same with the mask on.
