# Frozen-backbone replay argument

If the backbone is frozen, stored feature vectors remain valid under later
classifier updates. Replay gradients therefore optimize the old-task classifier
rows in the same feature space in which the old task was originally learned.

Positive BWT can occur when:

- the old classifier rows were not fully optimized at `R[i, i]`,
- replay continues to expose old-task gradients during later training,
- old and new classes can be separated by the shared linear head,
- the replay gradient is not dominated by simultaneous new-task gradients.

This argument is sufficient-condition reasoning. It does not guarantee positive
BWT for all tasks or all feature extractors.

