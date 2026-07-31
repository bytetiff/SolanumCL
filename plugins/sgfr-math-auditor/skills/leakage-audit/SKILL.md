---
name: leakage-audit
description: Use this skill when checking SGFR experiments for data leakage, split overlap, hash duplicates, label mapping errors, replay/test overlap, or anonymization issues.
---

Rule out leakage before interpreting unusually high positive BWT.

Required workflow:

1. Find train, validation, test, and replay index files if available.
2. Check exact path overlap and hash overlap between train/test splits.
3. Check that replay buffers contain only training examples or training
   features.
4. Verify that label mappings are stable and task-local labels are converted to
   the intended global labels.
5. Inspect duplicate images across splits if hashes are available.
6. Report unresolved evidence gaps explicitly.

