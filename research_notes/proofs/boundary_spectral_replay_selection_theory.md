# Mathematical basis for boundary-spectral replay selection

Status: conditional mathematical foundation, not a universal performance proof.

Date: 2026-05-26.

Related reports:

```text
reports/sgfr-bwt-analysis/rcal_boundary_crossing_interpretation.md
reports/sgfr-bwt-analysis/boundary_spectral_comparison.md
```

## 1. What this note proves

This note does not prove that `boundary_spectral` always improves final accuracy. Such a theorem would be false without strong assumptions about the feature distribution, task order, model capacity, replay loss, optimization, and buffer budget.

The purpose is narrower. We formalize why global margin is a valid diagnostic object, why points near the global decision boundary are high-leverage points for class-incremental accuracy, why pure low-margin selection can fail, and what conditional objective `boundary_spectral` approximates.

The mathematical status is:

| Statement | Type | Status |
|---|---|---|
| Class-IL accuracy equals probability of positive global margin | definition / identity | proved |
| Diagonal correction equals net boundary crossing | metric identity | proved |
| Cross-entropy replay increases the replayed sample's pairwise margin against competitors in the softmax scope | local optimization lemma | proved for one step |
| Only near-boundary samples can flip under small bounded margin perturbations | geometric lemma | proved |
| Pure low-margin top-k can destroy class coverage | counterexample | proved by construction |
| `boundary_spectral` estimates a mixture of full class risk and boundary conditional risk | conditional theorem | proved under gradient-approximation assumptions |
| `boundary_spectral` improves accuracy, forgetting, or cleaned BWT in general | empirical / theoretical performance claim | not proved |

## 2. Objects and notation

Let tasks be indexed by \(j=0,\ldots,T-1\). Task \(j\) contains classes \(C_j\). The set of all classes seen by the end of task \(j\) is

\[
C_{\le j}=\bigcup_{r=0}^j C_r.
\]

The feature extractor is frozen:

\[
z=\phi(x)\in\mathbb R^d.
\]

The trainable classifier head has logits

\[
s_c(z)=w_c^\top z+b_c.
\]

For a labelled example \((z,y)\), the global class-incremental margin after task \(j\) is

\[
m_j(z,y)=s_y(z)-\max_{c\in C_{\le j},\,c\ne y}s_c(z).
\]

The model predicts the correct class in strict Class-IL evaluation exactly when

\[
m_j(z,y)>0.
\]

For task \(i\), the strict accuracy after task \(j\) is

\[
R_{j,i}
=
\mathbb P_{(x,y)\sim\mathcal D_i}
\left[
m_j(\phi(x),y)>0
\right].
\]

The calibrated diagonal \(R^{cal}_{i,i}\) is measured after a short replay-only update of the linear head immediately after task \(i\), followed by restoring the original head. It is a diagnostic counterfactual, not a change to the training trajectory.

Define

\[
D_i=R^{cal}_{i,i}-R_{i,i}
\]

and

\[
BWT_i^{cal}=R_{T-1,i}-R^{cal}_{i,i}.
\]

Then

\[
BWT_i=D_i+BWT_i^{cal}.
\]

## 3. Assumptions

| ID | Assumption | Role |
|---|---|---|
| A1 | The feature extractor \(\phi\) is frozen during head replay and \(R^{cal}\) measurement. | Makes margin changes attributable to the linear head. |
| A2 | Evaluation is strict Class-IL: task-id is not used at inference. | Makes the relevant competitor set global over seen classes. |
| A3 | Replay updates optimize cross-entropy over a specified class scope \(S\). | Determines which classifier rows compete during replay. |
| A4 | Boundary-score selection is computed after training task \(j\), before storing task \(j\)'s examples. | Defines the selection-time margin. |
| A5 | Spectral selection provides some coverage of the class feature distribution. | Needed for any coverage claim about `spectral_weighted` or `boundary_spectral`. |
| A6 | Boundary-selected samples approximate the distribution of low-absolute-margin examples. | Needed for the conditional objective theorem. |

A5 and A6 are assumptions, not mathematical facts. They must be checked empirically through coverage, gradient alignment, and robustness across seeds and datasets.

## 4. Accuracy as a margin-sign probability

For strict Class-IL evaluation over \(C_{\le j}\), the predicted class is

\[
\hat y(z)=\arg\max_{c\in C_{\le j}}s_c(z).
\]

Therefore

\[
\hat y(z)=y
\quad\Longleftrightarrow\quad
s_y(z)>\max_{c\in C_{\le j},c\ne y}s_c(z)
\quad\Longleftrightarrow\quad
m_j(z,y)>0.
\]

Thus

\[
R_{j,i}
=
\mathbb P_{(x,y)\sim\mathcal D_i}
\left[m_j(\phi(x),y)>0\right].
\]

This is the reason the global margin is not an arbitrary term. It is the scalar whose sign directly determines strict Class-IL correctness.

## 5. Diagonal correction as boundary crossing

Let \(m^{diag}_i(x,y)\) be the global margin immediately after task \(i\), and \(m^{cal}_i(x,y)\) be the global margin after short replay-only head calibration.

Then

\[
R^{cal}_{i,i}-R_{i,i}
=
\mathbb P[m^{diag}_i\le 0,\;m^{cal}_i>0]
-
\mathbb P[m^{diag}_i>0,\;m^{cal}_i\le 0].
\]

Proof:

\[
R^{cal}_{i,i}-R_{i,i}
=
\mathbb E
\left[
\mathbf 1\{m^{cal}_i>0\}
-
\mathbf 1\{m^{diag}_i>0\}
\right].
\]

The difference of indicators is \(+1\) only for negative-to-positive crossings, \(-1\) only for positive-to-negative crossings, and \(0\) otherwise. Taking expectation gives the identity.

So the diagnostic gain \(D_i\) is exactly net boundary crossing. This is stronger than a correlation claim.

## 6. Why near-boundary examples are high-leverage

Let a replay update perturb the margin by

\[
\Delta m(z,y)=m^+(z,y)-m(z,y).
\]

Suppose the perturbation is bounded on a set \(A\):

\[
|\Delta m(z,y)|\le \epsilon
\quad\text{for all }(z,y)\in A.
\]

If the sign of the margin changes on \(A\), then

\[
|m(z,y)|\le \epsilon.
\]

Proof:

If \(m(z,y)>0\) and \(m^+(z,y)\le 0\), then

\[
|\Delta m(z,y)|\ge m(z,y).
\]

If \(m(z,y)\le 0\) and \(m^+(z,y)>0\), then

\[
|\Delta m(z,y)|\ge |m(z,y)|.
\]

In both cases \(|m(z,y)|\le |\Delta m(z,y)|\le \epsilon\).

This gives the first mathematical reason for a boundary-aware buffer: under small head updates, only examples close to the global boundary can change correctness. A replay buffer that never covers near-boundary examples may approximate the class distribution while missing the examples that control immediate accuracy changes.

## 7. Why strongly negative margins should not dominate selection

The previous lemma does not say "select the most negative margins." It says sign changes under small perturbations occur near the boundary.

For a pairwise competitor \(c\), write

\[
m_{yc}(z)=(w_y-w_c)^\top z.
\]

To flip a currently wrong pairwise decision with \(m_{yc}(z)<0\), a change \(\Delta v\) in \(v=w_y-w_c\) must satisfy

\[
(v+\Delta v)^\top z>0.
\]

Equivalently,

\[
\Delta v^\top z>-m_{yc}(z).
\]

By Cauchy-Schwarz,

\[
\|\Delta v\|\,\|z\|\ge \Delta v^\top z.
\]

Therefore any successful flip requires at least

\[
\|\Delta v\|>\frac{-m_{yc}(z)}{\|z\|}.
\]

Large negative margins are expensive to flip. They may be hard examples, mislabeled examples, outliers, or regions where the current representation is insufficient. Selecting them aggressively can spend buffer capacity on points that do not efficiently improve the global decision boundary.

This is the mathematical reason for replacing low-margin priority

\[
1-\operatorname{ranknorm}(m_n)
\]

with boundary proximity

\[
b_n=1-\operatorname{ranknorm}(|m_n|).
\]

The second score prioritizes low correction cost near the boundary rather than maximal current error.

## 8. Replay cross-entropy increases the replayed sample's margin

For a replay example \((z,y)\) and softmax scope \(S\), the loss is

\[
\ell_S(W;z,y)
=
-\log
\frac{\exp(s_y(z))}
{\sum_{k\in S}\exp(s_k(z))}.
\]

Let

\[
p_k=\frac{\exp(s_k(z))}{\sum_{r\in S}\exp(s_r(z))}.
\]

Ignoring bias for notation, or equivalently using augmented features \(\tilde z=(z,1)\), one gradient step gives

\[
w_k^+=w_k-\eta(p_k-\mathbf 1[k=y])z.
\]

For a competitor \(c\in S\), the pairwise margin change on the same replayed feature is

\[
m^+_{yc}(z)-m_{yc}(z)
=
\eta\left((1-p_y)+p_c\right)\|z\|^2
>0.
\]

Thus replay directly pushes the correct row toward \(z\) and the competitor row away from \(z\), but only for competitors inside the softmax scope. If replay is task-scoped, it may not correct global inter-task margins. If replay is old- or seen-scoped, it can correct global Class-IL margins.

This explains why `task`, `old`, and `seen` replay scopes can differ sharply even with the same buffer.

## 9. Why pure low-margin replay has no coverage guarantee

There is no theorem saying top-k low-margin selection preserves class coverage.

Counterexample:

Let one class distribution have two separated feature modes \(A\) and \(B\). Suppose mode \(A\) contains all examples with the lowest global margins, while mode \(B\) has high positive margins after the current task. A pure top-k low-margin selector can choose only examples from \(A\). If future updates drift the classifier rows around mode \(B\), the replay buffer gives no corrective signal for \(B\). Forgetting on \(B\) can increase even though the buffer contains the globally hardest examples at selection time.

This construction shows that "low margin" and "representative of the class" are different properties. A buffer method that replaces coverage with hardness can fail even if margin is a valid diagnostic.

The failed `spectral_margin` experiment is consistent with this counterexample: making margin priority too dominant harmed final accuracy, forgetting, and cleaned BWT.

## 10. Boundary-spectral selection

For each class \(y\), let the candidate set be

\[
I_y=\{n:y_n=y\}.
\]

Let \(B_y\) be the per-class buffer budget. Let \(\rho\in[0,1]\) be the boundary ratio.

The boundary quota is

\[
B_y^{bd}=\operatorname{round}(\rho B_y).
\]

The spectral quota is

\[
B_y^{sp}=B_y-B_y^{bd}.
\]

For each candidate \(n\in I_y\), compute the global margin

\[
m_n=s_{y_n}(z_n)-\max_{c\in C_{\le j},c\ne y_n}s_c(z_n).
\]

The boundary score is

\[
b_n=1-\operatorname{ranknorm}(|m_n|).
\]

High \(b_n\) means the point is close to the global decision boundary.

The `boundary_spectral` selector does:

1. Select \(B_y^{bd}\) examples with highest \(b_n\).
2. Remove them from the candidate set.
3. Fill the remaining \(B_y^{sp}\) slots using the spectral selection rule.

So `boundary_spectral` is not a pure boundary method. It is a coverage-first method with a bounded boundary quota.

The limit cases are:

\[
\rho=0
\quad\Rightarrow\quad
\text{pure spectral selection},
\]

\[
\rho=1
\quad\Rightarrow\quad
\text{pure boundary-proximity selection}.
\]

The useful regime, if it exists, should be small or moderate \(\rho\), not \(\rho=1\).

## 11. Conditional objective approximated by boundary-spectral replay

Let \(P_y\) be the feature distribution of class \(y\). Let \(P_{y,\tau}\) be the conditional boundary distribution

\[
P_{y,\tau}
=
P_y\left(\cdot\mid |m(z,y)|\le\tau\right).
\]

Define a mixed replay objective

\[
J_\rho(W)
=
\sum_y
\left[
(1-\rho)\mathbb E_{(z,y)\sim P_y}\ell(W;z,y)
+
\rho\mathbb E_{(z,y)\sim P_{y,\tau}}\ell(W;z,y)
\right].
\]

This objective says: preserve the full class distribution, but overweight the current global boundary region.

Let \(g_y=\nabla_W\mathbb E_{P_y}\ell\) and \(g_{y,\tau}=\nabla_W\mathbb E_{P_{y,\tau}}\ell\). Suppose the spectral subset estimator \(\hat g_y^{sp}\) satisfies

\[
\|\hat g_y^{sp}-g_y\|\le \epsilon_{sp},
\]

and the boundary subset estimator \(\hat g_y^{bd}\) satisfies

\[
\|\hat g_y^{bd}-g_{y,\tau}\|\le \epsilon_{bd}.
\]

Then the boundary-spectral gradient estimator

\[
\hat g_y^\rho=(1-\rho)\hat g_y^{sp}+\rho\hat g_y^{bd}
\]

satisfies

\[
\left\|
\hat g_y^\rho
-
\nabla_W
\left[
(1-\rho)\mathbb E_{P_y}\ell
+
\rho\mathbb E_{P_{y,\tau}}\ell
\right]
\right\|
\le
(1-\rho)\epsilon_{sp}+\rho\epsilon_{bd}.
\]

Proof:

\[
\begin{aligned}
&\left\|
(1-\rho)\hat g_y^{sp}+\rho\hat g_y^{bd}
-
\left((1-\rho)g_y+\rho g_{y,\tau}\right)
\right\| \\
&=
\left\|
(1-\rho)(\hat g_y^{sp}-g_y)
+
\rho(\hat g_y^{bd}-g_{y,\tau})
\right\| \\
&\le
(1-\rho)\|\hat g_y^{sp}-g_y\|
+
\rho\|\hat g_y^{bd}-g_{y,\tau}\| \\
&\le
(1-\rho)\epsilon_{sp}+\rho\epsilon_{bd}.
\end{aligned}
\]

This theorem is the core mathematical justification of `boundary_spectral`: it is a replay estimator for a mixed objective, not an unconditional accuracy theorem.

## 12. Interpretation of the method

The method should be interpreted as:

\[
\text{spectral coverage}
+
\text{bounded boundary correction}
\]

not as:

\[
\text{hard examples are best}.
\]

The diagnostic chain is:

\[
\text{strict Class-IL accuracy}
\leftrightarrow
\text{sign of global margin},
\]

\[
\text{diagonal correction}
=
\text{net global boundary crossing},
\]

\[
\text{near-boundary samples}
=
\text{low-cost candidates for sign changes},
\]

\[
\text{spectral component}
=
\text{coverage protection},
\]

\[
\text{boundary quota}
=
\text{targeted protection of globally vulnerable samples}.
\]

This is the mathematical reason `boundary_spectral` is a more defensible method than `global_margin` or high-weight `spectral_margin`.

## 13. What the current experiments support

The current CIFAR-100 result supports the following narrow claim:

`boundary_spectral` did not improve average final accuracy over `spectral_weighted`, but it reduced forgetting and improved cleaned BWT while reducing the diagonal correction \(D\). Therefore, the effect is not explained by inflating the ordinary BWT through a larger diagonal correction.

This is an empirical claim, not a theorem.

The current results do not yet prove:

```text
boundary_spectral is generally better than spectral_weighted
```

or

```text
global margin selection is a new state-of-the-art replay method
```

The mathematically safe claim is:

```text
Global margin provides a principled diagnostic of Class-IL correctness.
Boundary proximity provides a principled secondary replay signal.
It must be constrained by a coverage-preserving component.
```

## 14. Proof obligations before stronger claims

| Claim | Assumptions | Required lemma or evidence | Boundary cases | Falsifying test | Status |
|---|---|---|---|---|---|
| \(D_i\) equals net boundary crossing | Strict Class-IL margin definition | Indicator-difference identity | Ties at margin \(0\) | Recompute from saved margins | Proved up to tie convention |
| Replay updates increase replayed pairwise margins | CE loss, competitor in softmax scope | One-step gradient lemma | Competitor excluded from scope | Compare task vs old replay scope | Proved locally |
| Near-boundary samples are high-leverage | Bounded margin perturbation | Sign-change lemma | Large perturbations can flip non-boundary samples | Measure \(|m|\) of flipped samples | Proved conditionally |
| Pure low-margin selection can fail | Multi-modal class distribution | Coverage counterexample | If low-margin set is representative, failure need not occur | Compare mode coverage and gradient alignment | Proved as no-guarantee counterexample |
| Boundary-spectral approximates mixed objective | Spectral and boundary gradient estimators are accurate | Triangle inequality gradient bound | Poor spectral or boundary estimator | \(\cos(g_{full},g_{buffer})\) and coverage metrics | Proved conditionally |
| Boundary-spectral improves retention | Current protocol, budgets, seeds | Repeated experiments and paired statistical tests | Different datasets or architectures | CIFAR/LeafNet/CUB/ImageNet-R replication | Empirical, not proved |

## 15. Minimal next mathematical and empirical checks

The next checks should be chosen to validate the assumptions in the conditional theorem.

First, measure gradient alignment:

\[
\cos(g_{full},g_{buffer})
\]

for `spectral_weighted`, `spectral_margin`, and `boundary_spectral`.

Second, measure coverage:

\[
\text{mode coverage},\quad
\text{class prototype distance},\quad
\text{within-class covariance coverage}.
\]

Third, measure boundary coverage:

\[
\mathbb P_{buffer}(|m|\le\tau)
\quad\text{versus}\quad
\mathbb P_{full}(|m|\le\tau).
\]

Fourth, run paired statistical tests on:

\[
FM,\quad BWT^{cal},\quad D,\quad \text{net crossing},\quad AvgAcc.
\]

These checks directly target the assumptions that make the mathematical story meaningful.

## 16. Final mathematical position

The mathematical basis is not:

\[
\text{small margin selection must improve SGFR}.
\]

The mathematical basis is:

\[
\text{global margin is the correctness variable in strict Class-IL},
\]

\[
\text{calibrated diagonal gain is net crossing of this margin},
\]

\[
\text{near-boundary examples are the only examples that small head updates can flip},
\]

\[
\text{pure margin selection has no coverage guarantee},
\]

\[
\text{therefore margin should enter as a bounded boundary quota on top of a coverage-preserving selector}.
\]

That is the defensible theoretical foundation for `boundary_spectral`.
