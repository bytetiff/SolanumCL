# Boundary-Spectral Replay With Margin-Regime Gate

Status: formalized candidate method.

Scope: frozen-feature Class-IL, expanding linear head, feature replay buffer.

## 1. Problem

The ungated `boundary_spectral` rule adds a fixed quota of near-boundary examples to a spectral replay buffer. The architecture audit shows that this is not universally helpful.

Observed regimes:

| Backbone family | Diagonal correction \(D\) | Net crossing | Effect of boundary quota |
|---|---:|---:|---|
| ConvNeXt-Tiny, Swin-T | positive | positive | helps retention metrics |
| ResNet-34, ResNet-50 | negative or near zero | negative or near zero | hurts retention metrics |

Therefore the selection rule should depend on the current margin regime.

## 2. Objects

Let \(z=\phi(x)\in\mathbb R^d\) be the frozen feature vector.

Let the expanding linear head define logits

\[
s_c(z)=w_c^\top z+b_c.
\]

For a task \(j\), let \(C_j\) be the classes in the current task and \(C_{\le j}\) be all classes seen so far.

The strict global margin is

\[
m_{\le j}(z,y)=s_y(z)-\max_{c\in C_{\le j},c\ne y}s_c(z).
\]

The task-masked margin is

\[
m_j(z,y)=s_y(z)-\max_{c\in C_j,c\ne y}s_c(z).
\]

The strict diagonal accuracy is

\[
R_{j,j}=
\mathbb P_{(x,y)\sim\mathcal D_j}
\left[m_{\le j}(\phi(x),y)>0\right].
\]

The masked diagonal accuracy is

\[
R^{task}_{j,j}=
\mathbb P_{(x,y)\sim\mathcal D_j}
\left[m_j(\phi(x),y)>0\right].
\]

The operational gate statistic is

\[
G_j = R^{task}_{j,j}-R_{j,j}.
\]

This is not the same as \(D_j=R^{cal}_{j,j}-R_{j,j}\), but it is available before buffer insertion and measures the same type of global-vs-local classifier-head mismatch.

## 3. Gated Selection Rule

For each candidate replay example \((z_n,y_n)\), compute the global margin

\[
m_n=m_{\le j}(z_n,y_n).
\]

Define the boundary score

\[
b_n = 1-\operatorname{ranknorm}(|m_n|).
\]

Thus examples closest to the global decision boundary receive the largest score. Strongly negative outliers are not automatically prioritized.

Let \(B\) be the per-class budget and let \(\rho\in[0,1]\) be the boundary quota.

The gate is

\[
\gamma_j =
\mathbf 1[G_j\ge \tau],
\]

where \(\tau\) is the masked-vs-global gap threshold.

The effective boundary quota is

\[
\rho^{eff}_j = \gamma_j\rho.
\]

If \(\gamma_j=1\), select

\[
B_{boundary}=\lfloor \rho^{eff}_j B\rceil
\]

examples with largest \(b_n\), then fill the remaining budget with spectral weighted sampling.

If \(\gamma_j=0\), set \(B_{boundary}=0\) and use ordinary `spectral_weighted`.

## 4. Why The Gate Is Needed

The boundary quota is useful only if near-boundary examples represent correctable global classifier-head misplacement.

The empirical diagnostic for that regime is:

\[
R^{task}_{j,j}\gg R_{j,j}.
\]

This means the current task is mostly separable within its own classes, but poorly positioned against all seen classes.

In that case, near-boundary replay examples are plausible high-leverage points for correcting global margins.

If \(G_j\) is small, the task does not show a strong local-vs-global mismatch. Then adding boundary examples can over-sample ambiguous or hard examples and reduce spectral coverage.

## 5. Claim Taxonomy

| Claim | Type | Status |
|---|---|---|
| \(G_j=R^{task}_{j,j}-R_{j,j}\) measures local-vs-global diagonal mismatch | definition / diagnostic | algebraic definition |
| \(\rho^{eff}_j=\mathbf 1[G_j\ge\tau]\rho\) prevents boundary selection outside the target regime | algorithmic claim | implemented |
| The gate should protect ResNet-like regimes where \(D\le 0\) | empirical prediction | untested for the new gated run |
| The gate should preserve ConvNeXt/Swin benefits when \(G_j\) is large | empirical prediction | untested for the new gated run |
| The gate is a theorem of optimal buffer selection | theoretical claim | not claimed |

## 6. Proof Obligations

| Claim | Assumptions | Required lemma | Boundary cases | Falsifying test | Status |
|---|---|---|---|---|---|
| Boundary examples are useful in the positive correction regime | frozen features, linear head, large \(G_j\), positive \(D_j\) | near-zero margins have high probability of sign flip under replay update | noisy labels, badly calibrated features, over-hard examples | \(G_j\) large but gated method worsens \(BWT^{cal}\) and FM | empirical |
| Gate avoids harmful boundary quota in negative correction regime | \(G_j\) small when \(D_j\le 0\) | masked-global gap is a useful proxy for \(D_j\) | \(G_j\) large while \(D_j<0\) | ResNet run activates gate and worsens vs spectral | empirical |
| Gated method does not inflate ordinary BWT artifact | boundary quota should not increase \(D\) alone | if \(D\) grows but \(BWT^{cal}\) does not, method is artifact-prone | all tasks have low diagonal | gated run improves only ordinary BWT via larger \(D\) | empirical |

## 7. Falsification Tests

The method is weakened if:

\[
G_j\ge\tau
\]

often holds on ResNet-34 or ResNet-50 while `gated_boundary_spectral` still worsens \(BWT^{cal}\), FM, and average accuracy.

The method is weakened if:

\[
G_j<\tau
\]

often holds on ConvNeXt-Tiny or Swin-T, causing the gate to disable boundary selection and lose the previously observed retention benefit.

The method is not supported if it improves ordinary BWT only by increasing \(D\), while \(BWT^{cal}\) and FM do not improve.

## 8. Minimal Validation Plan

Run:

```text
spectral_weighted
boundary_spectral
gated_boundary_spectral
```

on:

```text
convnext_tiny
resnet50
swin_t
```

Compare:

```text
Avg Acc
FM
D
BWT_cal
net crossing
gate activation rate
```

Expected outcome:

```text
ConvNeXt-Tiny, Swin-T: gate mostly active on high-gap tasks, retention preserved.
ResNet-50: gate mostly inactive, performance close to spectral_weighted.
```

## 9. Safe Wording

`gated_boundary_spectral` is a conditional replay-selection rule. It uses global margin only when a masked-vs-global diagonal gap indicates that the current task is locally separable but globally mispositioned.

It should not be presented as a universal buffer-selection method until it is validated across additional datasets and architectures.
