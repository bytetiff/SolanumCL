---
name: quantization-adapter
description: Use this adapter with Math Research Lab when analyzing vector quantization, codebooks, product quantization, learned quantizers, or memory-accuracy trade-offs.
---

Apply the general audit protocol to quantization claims.

Domain objects:

- original vectors,
- codebook,
- assignment rule,
- quantized vectors,
- reconstruction error,
- downstream metric,
- memory budget.

Required checks:

1. Define the quantizer and memory accounting.
2. Measure reconstruction error and downstream metric degradation.
3. Check whether class margins or neighborhood structure are preserved.
4. Compare against simple baselines such as scalar quantization or random
   projection when appropriate.
5. Separate compression gain from task-specific retraining effects.

