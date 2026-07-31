# Handoff: APHA / Calibrated-Diagonal Neural Networks Submission

Date: 2026-06-26

Status: completed research project, manuscript submitted to *Neural Networks*. This handoff documents the work that was actually performed, the claims that were submitted, the evidence supporting them, the artifact locations, and the expected revision-response surface.

## 1. Submitted Manuscript

Title:

> A Calibrated-Diagonal Analysis of Backward Transfer in Class-Incremental Learning

Target journal:

> Neural Networks

Public code repository:

> https://github.com/bytetiff/apha-calibrated-diagonals

Local manuscript source:

- `paper/elsevier_cas/main.tex`
- `paper/elsevier_cas/main.pdf`
- `paper/elsevier_cas/references.bib`

Submission snapshot:

- `paper/submission_snapshot_2026-06-24/`

Main submission PDF:

- `paper/submission_snapshot_2026-06-24/manuscript_main.pdf`

Submission support documents:

- `paper/submission_snapshot_2026-06-24/submission_documents/cover_letter.pdf`
- `paper/submission_snapshot_2026-06-24/submission_documents/highlights.pdf`

Public repository staging copy:

- `release/apha-calibrated-diagonals/`

## 2. One-Sentence Research Summary

The work studies a diagnostic failure mode in class-incremental learning: ordinary diagonal entries of the accuracy matrix can be depressed by global class competition in trainable-head replay methods, which can distort backward-transfer interpretation; the paper introduces calibrated-diagonal diagnostics and APHA, a replay-only post-task classifier-head alignment module for ER and DER++.

## 3. Central Problem

Class-incremental learning commonly reports an accuracy matrix \(R\), where \(R_{i,j}\) is task \(i\) accuracy after learning task \(j\). Ordinary backward transfer compares the final column with the diagonal:

\[
\operatorname{BWT}
=
\frac{1}{T-1}
\sum_{i=0}^{T-2}
\left(R_{i,T-1}-R_{i,i}\right).
\]

The problem is that \(R_{i,i}\) is not merely "how well task \(i\) was learned." In task-agnostic Class-IL, \(R_{i,i}\) is already a global accuracy over all classes seen up to task \(i\). A low diagonal can therefore reflect at least two different situations:

1. poor within-task separability;
2. poor inter-task score placement or classifier-head alignment.

The paper focuses on the second situation in frozen-feature protocols with trainable linear classifier heads.

## 4. Core Contribution Claims

The submitted manuscript makes three bounded contributions.

1. It reframes the diagonal of the Class-IL accuracy matrix as an object that can be underestimated by global class competition.
2. It defines calibrated-diagonal diagnostics: masked-global Gap, calibrated diagonal correction \(D\), and calibrated backward transfer \(BWT_{\mathrm{cal}}\).
3. It proposes Adaptive Post-task Head Alignment (APHA), a replay-only post-task head update for methods with trainable classifier heads.

Important boundary:

The paper does not claim state-of-the-art performance over modern PTM/PEFT continual learning methods. It claims that diagonal underestimation is measurable in the tested protocol and that APHA reduces the residual calibrated correction for ER and DER++ hosts.

## 5. Diagnostic Definitions

### 5.1 Ordinary Global Diagonal

After task \(i\), ordinary diagonal accuracy is computed by predicting among all classes seen so far:

\[
R_{i,i}.
\]

This value mixes within-task discrimination with global class competition.

### 5.2 Task-Masked Diagonal

Task-masked evaluation restricts the argmax to the current task class set \(C_i\):

\[
\hat{y}^{masked}_i(x)
=
\arg\max_{c\in C_i} f_i(x)_c.
\]

The corresponding task-masked diagonal is

\[
R^{masked}_{i,i}.
\]

### 5.3 Masked-Global Gap

\[
G_i
=
R^{masked}_{i,i}-R_{i,i}.
\]

Interpretation:

- large \(G_i\) means that removing global competition reveals much higher within-task performance;
- \(G_i\) is diagnostic and not used directly from test data to choose APHA steps.

### 5.4 Calibrated Diagonal

A temporary replay-only calibration head is trained using training-side data available at the end of task \(i\), without using test examples. The feature extractor remains frozen. The calibrated task-\(i\) global accuracy is

\[
R^{cal}_{i,i}.
\]

### 5.5 Calibrated Diagonal Correction

\[
D_i
=
R^{cal}_{i,i}-R_{i,i},
\qquad
D
=
\frac{1}{T}
\sum_{i=0}^{T-1}D_i.
\]

Interpretation:

- \(D_i\) estimates how much of the ordinary diagonal is recoverable by replay-only head calibration;
- \(D\) is a mean diagnostic correction, not a replacement for final accuracy.

### 5.6 Calibrated BWT

\[
\operatorname{BWT}_{cal}
=
\frac{1}{T-1}
\sum_{i=0}^{T-2}
\left(R_{i,T-1}-R^{cal}_{i,i}\right).
\]

Interpretation:

- \(BWT_{cal}\) changes the reference point for BWT;
- when ordinary BWT is high but \(BWT_{cal}\) is much lower, part of the positive BWT may come from an underestimated ordinary diagonal.

## 6. APHA Method

APHA is a training-side post-task module for trainable linear heads.

After task \(i\):

1. compute a training-side masked-global gap \(G_i^{train}\);
2. map that gap to a normalized alignment intensity:

\[
a_i
=
\operatorname{clip}
\left(
\frac{G_i^{train}-\tau_{low}}
{\tau_{high}-\tau_{low}},
0,1
\right);
\]

3. choose a replay-only head-update budget:

\[
K_i
=
\lceil a_iK_{max}\rceil;
\]

4. freeze the feature extractor;
5. update only the classifier head on replay mini-batches for \(K_i\) cross-entropy steps.

Submitted hyperparameters:

- \(K_{max}=100\);
- \(\tau_{low}=10\);
- \(\tau_{high}=35\);
- fixed learning rate for APHA/head calibration;
- replay-only updates, no test labels.

Scope:

- APHA applies to ER and DER++ in the submitted work.
- APHA is not applied to NCM, FeCAM, or RanPAC because those methods do not have an SGD-trained post-task linear head in the same sense.

## 7. Experimental Protocol

Backbone:

- frozen ConvNeXt-Tiny pre-trained on ImageNet-1k;
- 768-dimensional frozen features.

Datasets:

- CIFAR-100, 10 tasks;
- CUB-200-2011, 10 tasks;
- Stanford Cars, 14 tasks, official class-folder split;
- LeafNet-CIL, 14 plant-domain tasks.

Main trainable-head methods:

- ER;
- ER + APHA, reported as `Proposed ER (APHA)`;
- ER + WA;
- ER + BiC;
- DER++;
- DER++ + APHA, reported as `Proposed DER++ (APHA)`;
- DER++ + WA;
- DER++ + BiC.

Contextual non-SGD classifier baselines:

- NCM;
- FeCAM;
- RanPAC.

Training and memory:

- replay memory budget: 5000 feature examples;
- ER stores features and labels;
- DER++ stores features, labels, and logits;
- DER++ uses \(\alpha=0.5\) and \(\beta=0.5\);
- head training: 30 epochs per task;
- batch size: 64;
- learning rate: \(3\cdot 10^{-4}\);
- diagnostic calibration: \(K_{cal}=200\) temporary head-update steps;
- BiC validation holdout: 10 percent of the 5000 memory budget, so 500 validation examples and 4500 replay examples.

Runs:

- five runs per reported setting;
- results reported as mean plus sample standard deviation.

## 8. Main Evidence Submitted

### 8.1 APHA Accuracy Deltas

Paired seed-level tests over five matched seeds showed positive average-accuracy deltas in all eight host comparisons:

- ER hosts: +0.96 to +3.92 percentage points;
- DER++ hosts: +0.24 to +5.54 percentage points;
- reported \(p \le 0.038\).

### 8.2 Gap Reductions

Gap decreases in all eight Proposed comparisons:

- ER hosts: 8.64 to 31.15 percentage-point reductions;
- DER++ hosts: 2.73 to 18.13 percentage-point reductions;
- reported \(p < 0.001\).

### 8.3 Calibrated Correction \(D\)

The calibrated diagonal correction \(D\) decreases in all eight Proposed comparisons.

Six reductions meet \(p<0.05\). The Stanford Cars reductions for ER and DER++ do not meet that threshold.

### 8.4 Interpretation of DER++ Results

DER++ + APHA is supportive but not the strongest empirical story. The submitted manuscript intentionally softens the DER++ claim:

- APHA improves DER++ mean average accuracy across the reported datasets;
- the diagnostic reduction is smaller for DER++ than for ER in several settings;
- the main claim is mechanism-consistent head alignment, not universal dominance.

## 9. Table and Figure Map

### Figure 1

Purpose:

- show empirical diagonal underestimation;
- panel (a): ordinary, calibrated, and masked diagonals in one representative ER/CUB run;
- panel (b): five-run means of Gap and \(D\) for ER and DER++ across datasets.

Important caption detail:

- panel (a) uses accuracy in percent;
- panel (b) uses differences in percentage points;
- colors and marker semantics are explicitly defined.

### Figure 2

Purpose:

- show APHA workflow.

Color semantics:

- blue: frozen feature extractor;
- green: trainable or updated classifier-head components;
- violet: gap computation;
- amber: APHA adaptive controller;
- gray: data storage and carry-forward path.

### Figure 3

Purpose:

- show accuracy--alignment trade-off across classifier families;
- demonstrate that final accuracy and diagonal underestimation are not the same property.

Important interpretation:

- prototype/analytic methods are context;
- APHA evidence comes from paired host-to-APHA movements.

### Tables 1--4

Dataset-specific trainable-head results:

- CIFAR-100;
- CUB-200-2011;
- Stanford Cars;
- LeafNet-CIL.

Rows include ER/DER++, Proposed APHA variants, WA, and BiC.

Ranking:

- best bold;
- top-2 underlined;
- \(D\) ranked by closeness to zero;
- BWT ranked only for compact table reading, with interpretation caveat.

### Table 5 / Table 6 Context

Depending on compiled numbering, the classifier-family context table is the unranked table that includes:

- Proposed ER (APHA);
- Proposed DER++ (APHA);
- NCM;
- FeCAM;
- RanPAC.

Important interpretation:

- this table is not a leaderboard;
- APHA preserves and aligns an SGD-trained replay head;
- NCM, FeCAM, and RanPAC replace that head with prototype or analytic rules;
- \(D\) and \(BWT_{cal}\) are omitted for non-SGD classifiers because they are not directly applicable.

## 10. What the Paper Claims

Supported claims:

1. In the tested frozen-feature Class-IL protocol, ER and DER++ can exhibit large masked-global diagonal gaps.
2. A temporary replay-only calibrated head can recover part of the ordinary diagonal.
3. Ordinary BWT can be affected by an underestimated diagonal reference.
4. APHA reduces Gap and \(D\) relative to the corresponding ER/DER++ hosts in the tested settings.
5. APHA improves mean average accuracy in all reported paired host comparisons.
6. Prototype and analytic classifiers provide useful classifier-family context but are not APHA targets.

## 11. What the Paper Does Not Claim

Do not claim the following in revisions or follow-up communication:

1. APHA is universally better than NCM, FeCAM, or RanPAC.
2. APHA is state-of-the-art over PTM/PEFT Class-IL.
3. Calibrated BWT replaces final accuracy.
4. The diagonal gap proves representation quality.
5. Head alignment explains all forgetting.
6. The frozen-feature protocol covers full end-to-end Class-IL.
7. BiC or WA are invalid methods generally; the submitted results are protocol-specific.

## 12. Likely Reviewer Questions and Prepared Answers

### Q1. Is APHA just extra training?

Prepared answer:

APHA is extra post-task head optimization, but not arbitrary extra training. Its step budget is selected from a training-side masked-global gap, and only the classifier head is updated. The paper should acknowledge that fixed-step controls would further isolate adaptivity. If requested, add an ablation:

- fixed 100 head steps;
- fixed 50 head steps;
- APHA adaptive steps;
- no head alignment.

### Q2. Why compare with NCM, FeCAM, and RanPAC if APHA cannot apply to them?

Prepared answer:

Those rows provide classifier-family context, not a direct APHA leaderboard. APHA modifies an SGD-trained replay head, while prototype/analytic methods replace that head. The revised text should preserve this separation.

### Q3. Why frozen ConvNeXt-Tiny?

Prepared answer:

Frozen features isolate classifier-head dynamics and make the diagonal-reference problem measurable without representation drift. Full e2e training is a natural future direction but would mix representation drift with head alignment.

### Q4. Does APHA use test data?

Prepared answer:

No. Test-side masked Gap is reported as a diagnostic. APHA uses a training-side analogue \(G_i^{train}\) to choose \(K_i\), and replay-only training-side data for head updates.

### Q5. Does BiC suffer because validation samples reduce replay capacity?

Prepared answer:

Yes, by design in the chosen replay-holdout protocol. The total memory budget remains fixed at 5000. With 10 percent BiC validation, effective replay capacity is 4500. This is reported as part of a fair total-memory comparison, not as a general statement about BiC.

### Q6. Why are \(D\) and \(BWT_{cal}\) not reported for NCM/FeCAM/RanPAC?

Prepared answer:

The calibrated diagonal is defined through temporary replay-only calibration of a trainable classifier head. Prototype and analytic classifiers require a different calibration analogue. Reporting the same metric would be methodologically misleading.

### Q7. Is positive BWT necessarily bad or artificial?

Prepared answer:

No. The paper argues that positive BWT can be partly influenced by a depressed diagonal reference. The claim is diagnostic: BWT should be interpreted alongside the diagonal gap and calibrated correction.

## 13. Known Limitations

Submitted limitations:

- frozen ConvNeXt-Tiny features;
- no full end-to-end fine-tuning;
- APHA adapts only step count, not optimizer, learning rate, or sampling;
- APHA defined only for trainable heads;
- PTM/PEFT methods are referenced but not reproduced;
- LeafNet-CIL requires a dataset/provenance statement.

Additional revision-sensitive limitations:

- fixed-step APHA ablation may be requested;
- task-order sensitivity may be requested;
- memory-size sensitivity may be requested;
- broader backbone sensitivity may be requested;
- paired tests have only five seeds, which is acceptable but limited.

## 14. Reproducibility and Artifacts

Public repository:

- `https://github.com/bytetiff/apha-calibrated-diagonals`

Local public-repo staging copy:

- `release/apha-calibrated-diagonals/`

The repository is intended to contain:

- code;
- configurations;
- task definitions;
- sanitized result files;
- paired statistics;
- reproduction instructions.

It should not contain:

- manuscript source;
- Elsevier template;
- cover letter;
- highlights;
- raw datasets;
- extracted features;
- checkpoints;
- virtual environments;
- local absolute paths.

Submission snapshot:

- `paper/submission_snapshot_2026-06-24/`

Snapshot manifest:

- `paper/submission_snapshot_2026-06-24/MANIFEST.md`

Key snapshot hashes are recorded in the manifest.

## 15. Important Local Files

Manuscript:

- `paper/elsevier_cas/main.tex`
- `paper/elsevier_cas/main.pdf`
- `paper/elsevier_cas/references.bib`

Figures:

- `paper/elsevier_cas/figures/figure1_diagonal_underestimation.pdf`
- `paper/elsevier_cas/figures/figure2_apha_method.png`
- `paper/elsevier_cas/figures/figure2_apha_gap_d.pdf`
- `paper/elsevier_cas/figures/figure3_accuracy_alignment_tradeoff.pdf`

Cover letter and highlights:

- `paper/cover_letter.md`
- `paper/cover_letter.tex`
- `paper/cover_letter.pdf`
- `paper/highlights.tex`
- `paper/highlights.pdf`

Earlier Markdown draft:

- `paper/draft.md`

Do not treat `paper/draft.md` as the source of truth after the Elsevier conversion. Use `paper/elsevier_cas/main.tex`.

## 16. Result Sources

Primary results are under:

- `reports/runs/`

Expected result file pattern:

- `*_results.json`

The repo also contains exploratory/older runs, including CECR and earlier SGFR-style experiments. Do not mix those into the submitted APHA result tables unless explicitly re-audited.

The submitted manuscript is the source of truth for final table values unless a revision requires recomputation from JSON.

## 17. Revision Response Strategy

If reviewers request more experiments, prioritize in this order:

1. fixed-step APHA control;
2. memory-size sensitivity;
3. task-order sensitivity on CIFAR-100;
4. one additional backbone or feature extractor;
5. optional e2e pilot only if specifically requested.

Avoid over-expanding into PTM/PEFT or full e2e unless the revision decision requires it.

If reviewers challenge novelty:

- emphasize diagnostic interpretation of the diagonal reference;
- distinguish from BiC/WA as post-task correction methods;
- distinguish from NCM/FeCAM/RanPAC as classifier-family alternatives;
- state that APHA is a method module, while calibrated diagonal is the methodological diagnostic contribution.

If reviewers challenge APHA as extra optimization:

- add fixed-step controls;
- report actual \(K_i\) distribution if logs preserve it;
- compare adaptive vs fixed budget with equal or similar total steps.

If reviewers challenge Table 6 / classifier-family context:

- make caption more explicit;
- remove ranking across classifier families;
- keep APHA rows if needed but state they are not directly comparable to non-SGD classifiers.

## 18. Evidence Strength Assessment

Evidence level by claim:

| Claim | Evidence level | Confidence | Notes |
|---|---:|---|---|
| Large diagonal gaps exist in ER/DER++ frozen-feature protocol | 3 | medium-high | Supported by repeated runs across four datasets |
| APHA reduces Gap relative to host methods | 3 | high | All eight paired comparisons reduce Gap |
| APHA reduces \(D\) relative to host methods | 3 | medium | All reduce mean \(D\), two Stanford reductions not significant at \(p<0.05\) |
| APHA improves average accuracy relative to host methods | 3 | medium | All paired means improve, five seeds |
| Positive BWT may be inflated by diagonal underestimation | 2--3 | medium | Diagnostic and calibrated-reference evidence |
| Head alignment is the full mechanism behind forgetting | not claimed | n/a | Must not be claimed |
| APHA generalizes to non-head classifiers | not claimed | n/a | Requires new method definition |

## 19. Future Work Already Implied

The most natural continuation is not simply "e2e CIL." It is:

> representation drift and classifier-head bias jointly distort accuracy-based BWT, motivating a multi-metric diagnostic profile.

This should be treated as a separate project, not retrofitted into the submitted manuscript unless requested by reviewers.

Candidate future project file:

- `research_notes/next_project_handoff_multi_observable_bwt.md`

## 20. Clean Handoff Summary

The submitted APHA work is a bounded diagnostic and method paper. Its central object is the Class-IL diagonal reference. Its central metric contribution is calibrated-diagonal reporting. Its method contribution is APHA for replay methods with trainable linear heads. Its strongest empirical evidence is paired ER/DER++ host comparison across four datasets under frozen ConvNeXt-Tiny features. Its main limitation is that representation drift is intentionally excluded by the frozen-feature protocol. Its likely revision surface is fixed-step controls, memory/task-order sensitivity, and clearer separation between APHA and non-SGD classifier families.

## 21. 2024--2026 Literature Scan: Representation Drift, PEFT, Metrics, and Classifier Bias

Scan date: 2026-06-29.

Query intent:

> ("class-incremental learning" OR "continual learning") AND ("representation drift" OR "feature drift" OR "end-to-end fine-tuning" OR "backbone fine-tuning" OR "parameter-efficient fine-tuning" OR adapters OR prompts) AND ("backward transfer" OR forgetting OR "accuracy matrix" OR metrics) AND ("classifier head" OR "classifier bias" OR "class competition" OR calibration OR margin) NOT arXiv NOT MDPI NOT "Scientific Reports"

Filter applied:

- included 2024--2026 peer-reviewed or publisher-indexed conference/journal records;
- excluded arXiv records, MDPI journals, Scientific Reports, and preprint-only SSRN/TechRxiv/Zenodo records from the main evidence set;
- used Crossref/OpenAlex metadata and DOI landing pages as publication checks.

### 21.1 High-Relevance Sources

| Year | Source | Work | Relevance to APHA / calibrated diagonal |
|---:|---|---|---|
| 2024 | *Nature* | [Loss of plasticity in deep continual learning](https://doi.org/10.1038/s41586-024-07711-7) | Strong external support for treating continual end-to-end training as a plasticity/representation problem distinct from frozen-head diagnostics. |
| 2024 | IJCNN | [Representation Space Maintenance: Against Forgetting in Continual Learning](https://doi.org/10.1109/ijcnn60899.2024.10651144) | Direct representation-space framing of forgetting; useful for future drift-vs-head decomposition. |
| 2024 | AAAI | [Fine-Grained Knowledge Selection and Restoration for Non-exemplar Class Incremental Learning](https://doi.org/10.1609/aaai.v38i7.28523) | Non-exemplar CIL method; relevant to representation preservation without old data. |
| 2025 | TPAMI | [PASS++: A Dual Bias Reduction Framework for Non-Exemplar Class-Incremental Learning](https://doi.org/10.1109/tpami.2025.3568886) | Very close to APHA framing: explicitly separates representation bias and classifier bias as causes of forgetting. |
| 2024 | IEEE TCSVT | [CEAT: Continual Expansion and Absorption Transformer for Non-Exemplar Class-Incremental Learning](https://doi.org/10.1109/tcsvt.2024.3502837) | Explicitly names the plasticity-stability dilemma and classifier bias in non-exemplar CIL. |
| 2026 | IEEE TCSVT | [Sculpting Margin Penalty: Intra-Task Adapter Merging and Classifier Calibration for Few-Shot Class-Incremental Learning](https://doi.org/10.1109/tcsvt.2026.3670880) | Direct 2026 evidence that adapters, margins, and classifier calibration remain active FSCIL topics. |
| 2024 | *Neural Networks* | [Less confidence, less forgetting: Learning with a humbler teacher in exemplar-free Class-Incremental learning](https://doi.org/10.1016/j.neunet.2024.106513) | Relevant to calibration/confidence and forgetting under exemplar-free CIL. |
| 2024 | AAAI | [Defying Imbalanced Forgetting in Class Incremental Learning](https://doi.org/10.1609/aaai.v38i14.29555) | Important metric caveat: average incremental accuracy can hide per-class imbalance in forgetting. |
| 2024 | AAAI | [Cross-Class Feature Augmentation for Class Incremental Learning](https://doi.org/10.1609/aaai.v38i12.29216) | Relevant to class interaction and feature-level augmentation as a forgetting control. |
| 2024 | *Medical Image Analysis* | [CCSI: Continual Class-Specific Impression for data-free class incremental learning](https://doi.org/10.1016/j.media.2024.103239) | Data-free CIL; useful comparison point for replay-free class-specific memory/impression approaches. |
| 2024 | CVPR | [OrCo: Towards Better Generalization via Orthogonality and Contrast for Few-Shot Class-Incremental Learning](https://doi.org/10.1109/cvpr52733.2024.02717) | Margin/orthogonality/contrastive geometry for FSCIL; relevant to class competition. |
| 2024 | CVPR | [Pre-trained Vision and Language Transformers are Few-Shot Incremental Learners](https://doi.org/10.1109/cvpr52733.2024.02254) | PTM-based FSCIL context; supports reviewer expectation that PTM/PEFT baselines are now standard context. |
| 2024 | CVPR | [Expandable Subspace Ensemble for Pre-Trained Model-Based Class-Incremental Learning](https://doi.org/10.1109/cvpr52733.2024.02223) | Strong PTM-CIL reference: efficient updates while avoiding overwriting old classes. |
| 2025 | AAAI | [MOS: Model Surgery for Pre-Trained Model-Based Class-Incremental Learning](https://doi.org/10.1609/aaai.v39i19.34281) | Explicitly reports parameter drift and retrieval-level forgetting in PTM-based CIL. |
| 2025 | AAAI | [Compress to One Point: Neural Collapse for Pre-Trained Model-Based Class-Incremental Learning](https://doi.org/10.1609/aaai.v39i20.35448) | Neural-collapse geometry for PTM-CIL; relevant to margins, classifier geometry, and compact class prototypes. |
| 2025 | AAAI | [Adaptive Decision Boundary for Few-Shot Class-Incremental Learning](https://doi.org/10.1609/aaai.v39i17.34020) | Direct decision-boundary/margin relevance for FSCIL. |
| 2024 | LNCS | [PILoRA: Prototype Guided Incremental LoRA for Federated Class-Incremental Learning](https://doi.org/10.1007/978-3-031-73650-6_9) | PEFT/LoRA evidence in federated CIL; relevant to adapter-style future work. |
| 2024 | ACM | [PIP: Prototypes-Injected Prompt for Federated Class Incremental Learning](https://doi.org/10.1145/3627673.3679794) | Prompt-based rehearsal-free FCIL; relevant to prompt/prototype coupling. |
| 2024 | ACM | [Class Balance Matters to Active Class-Incremental Learning](https://doi.org/10.1145/3664647.3680822) | Reinforces that class balance and sample selection affect incremental metrics and head competition. |
| 2024 | AAAI | [HOP to the Next Tasks and Domains for Continual Learning in NLP](https://doi.org/10.1609/aaai.v38i13.29349) | Useful metrics/context reference for CL across tasks/domains and transfer/forgetting reporting. |

### 21.2 Synthesis for the APHA Paper

1. The 2024--2026 literature strongly supports the submitted limitation that frozen-feature APHA intentionally removes representation drift. Current work treats representation drift, plasticity loss, and PTM parameter drift as central mechanisms, especially in end-to-end and PTM-based CIL.

2. The closest external framing is PASS++: it explicitly separates representation bias and classifier bias. This is useful in revisions because APHA can be positioned as a narrower replay-head diagnostic/method, not as a full solution to representation bias.

3. Classifier calibration, margins, decision boundaries, and class imbalance remain live topics. Sculpting Margin Penalty, Adaptive Decision Boundary, OrCo, and Defying Imbalanced Forgetting all support reviewer-facing language that head geometry and class competition can distort aggregate metrics.

4. PTM/PEFT methods are now standard context. EASE, MOS, PILoRA, PIP, and related PTM-CIL/FSCIL work make it risky to imply SOTA breadth. The current manuscript should keep the stronger claim: APHA diagnoses and reduces replay-head diagonal underestimation in a frozen-feature protocol.

5. Metric caution is well supported. Defying Imbalanced Forgetting shows that average accuracy can hide per-class forgetting imbalance; APHA's calibrated diagonal and \(BWT_{cal}\) can be framed as another metric audit: the diagonal reference itself can be biased by class competition.

### 21.3 Revision Use

If reviewers ask for modern context, cite PASS++, CEAT, Sculpting Margin Penalty, MOS, EASE, OrCo, and Defying Imbalanced Forgetting before adding any broad survey claims.

If reviewers ask whether APHA handles representation drift, answer:

> No. The submitted protocol freezes the feature extractor to isolate classifier-head diagonal underestimation. Recent work on plasticity loss, representation-space maintenance, and PTM parameter drift motivates a separate follow-up where representation drift and classifier-head bias are measured jointly.

If reviewers ask for additional metrics, answer:

> The calibrated diagonal is complementary to average incremental accuracy and ordinary BWT. It audits whether the diagonal baseline used by BWT is depressed by global class competition. It should be reported alongside final accuracy, ordinary BWT, forgetting, per-class imbalance, and class/head calibration measures rather than replacing them.
