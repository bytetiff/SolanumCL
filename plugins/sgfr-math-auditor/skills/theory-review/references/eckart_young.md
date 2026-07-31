# Eckart-Young role in SGFR

For class feature matrix `F_c`, the top-k right singular vectors minimize
rank-k reconstruction error in Frobenius norm. SGFR uses this fact to assign
higher sampling probability to features aligned with high-variance directions in
the class feature subspace.

The theorem does not imply:

- selected samples are always nearest to class prototypes,
- spectral selection always beats random selection,
- noisy sample singular vectors always recover the true latent subspace.

It supports a variance-recovery interpretation of the replay selection rule.

