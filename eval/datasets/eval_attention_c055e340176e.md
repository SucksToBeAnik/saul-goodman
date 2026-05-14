# Eval report — attention

- Run ID: `c055e340176e`
- Drafter: `gemma4:latest`
- Judge: `qwen3.5:9b`
- Started: 2026-05-14T20:10:48.240819+00:00
- Finished: 2026-05-14T20:20:51.181197+00:00
- Config: lessons=True, planner=True, top_k=8

## Aggregate

- **Support score**: 66.7%
- **Strict support score**: 100.0%
- Categories: supported: 2, uncited: 1
- Numeric exactness: 80.0% (4/5)
- Fact recall: 100.0% (4/4)
- Refusal correctness: 100.0% (1/1)

## Per question

### q1 — What is the complexity per layer for Self-Attention: Convolutional?

Draft:

```
The complexity per layer for Self-Attention: Convolutional is $\overline{O}(n^2 \cdot d)$ and $O(k \cdot n \cdot d^2)$ [E3].
```

Claims:
  1. **[supported]** _cites=[E3]_ — The complexity per layer for Self-Attention: Convolutional is $\overline{O}(n^2 \cdot d)$ and $O(k \cdot n \cdot d^2)$
     - The evidence table explicitly lists the complexities $ar{O}(n^2 	ext{ } d)$ and $O(k 	ext{ } n 	ext{ } d^2)$ for the Self-Attention: Convolutional layer, matching the claim.

Expected facts:
  - ✓ O( n^2 · d )
  - ✓ O( k · n · d^2 )

### q2 — Which model achieved a BLEU EN-FR score of 40.46?

Draft:

```
The model ConvS2S achieved a BLEU EN-FR score of 40.46 on the newstest2014 test, according to Table 2 [E1].
```

Claims:
  1. **[supported]** _cites=[E1]_ — The model ConvS2S achieved a BLEU EN-FR score of 40.46 on the newstest2014 test, according to Table 2.
     - The evidence table explicitly lists the ConvS2S model with a BLEU EN-FR score of 40.46 on the newstest2014 test.

Expected facts:
  - ✓ ConvS2S
  - ✓ 40.46

### q3 — Does the document state the GDP of Lithuania in 1973?

Draft:

```
The provided evidence does not state the GDP of Lithuania in 1973 [UNGROUNDED].
```

Claims:
  1. **[uncited]** _cites=[—]_ — The provided evidence does not state the GDP of Lithuania in 1973.
     - Claim has no valid citations.
     - ⚠ numeric mismatch: 1973

_Refusal check: correctly refused_
