# V5 — response to the three simulated reviewers

This document records an internal simulated peer review and the implemented changes, not a decision by KAIS or any external referee. The prior V4 is preserved. V5 protocol was committed on 2026-12-27 before the new fits at df0c035196b0196548d60a8499132065c25dd28a.

## Reviewer 1 — contribution, relevance and literature

- **Novelty too close to known graph-free baselines and smoothness diagnostics.** The revised question is deliberately narrow: when a specified observed graph filter beats randomized propagation yet loses to the raw predictor, and whether the null contrast adds operational decision value. The paper explicitly credits Luan et al. (2024) and Katsman et al. (2026); NTV and NSV are evaluated using the released implementation of their mathematical definitions, with label NSV restricted to available labels. This is not a claim to invent the decomposition or the underlying controls.
- **A weak selection gain does not justify a novel method.** V5 no longer sells the gate as an improvement. Six transfer calibrators use only the earlier development cases, excluding the target benchmark identity. The fixed Gate75 loses 0.83/0.25/0.01 pp against ordinary validation in the benchmark/plain/heterogeneous panels. Adding null features to validation plus smoothness changes F1 by -0.31/+0.12/-0.15 pp. Negative results stay in the paper.
- **Potentially harmful interpretation.** Across 696 fresh cases, 147 strict sign reversals (34 with both contrasts beyond 5 pp). The edge-count null produces 134 strict reversals and changes the sign of the null contrast in 80 cases. The paper reports both comparisons, avoids causal interpretation and recommends the raw predictor as a required baseline.

## Reviewer 2 — experimental quality

- **Insufficient graph breadth and simulated realizations.** Added Amazon-Computers and Coauthor-CS, plus 192 independently generated plain SBM and 96 degree-heterogeneous graphs. Real benchmark masks have fresh seeds but may share nodes with prior masks. 120 real and 576 synthetic matched cases; 14,880 core candidate fits with zero convergence warnings.
- **Weak uncertainty estimates.** Resample whole named graphs, and independent realizations within factorial cells, with paired label budgets intact; 2,000 fixed resamples. Report descriptive variability, not population inference or p-values over individual correlated fits. Point estimates and all percentile gate sensitivities are retained.
- **Dependence on a single null.** In addition to the finite degree-preserving swap procedure, compare two independent exact-edge-count nulls per graph. The finite swap distribution is not claimed uniform.
- **Nonlinear and modern architectures.** Execute 108 matched MLP cases, and 18 official masks with two learner families (36 mask/model records). Exact byte-verified GPR-GNN and SGFormer model classes on four benchmarks, c-IGNN on Amazon-ratings, two masks and three edge conditions each, three profiles per condition: 162 upstream candidate fits. No assertion of published-score reproduction. c-IGNN still performs poorly and first-launch index-dtype correction is disclosed. MLP retains 26 strict reversals. Broader tuning and matched-null official splits remain limitations.
- **Costs.** Record wall times and peak RSS and compare candidate counts; the binary null diagnostic requires 5x/3x the candidate fits for named/synthetic panels. Concurrent timings are descriptive, not a dedicated latency benchmark.

## Reviewer 3 — reproducibility, rigor and writing

- **Prevent post-outcome tuning.** V5 protocol and planned optional c-IGNN audit predate outcome computation; V4 is declared development, not independent confirmation. All V5 cases, negative findings and limitations retained.
- **Traceable results.** Exact candidate metric and selected prediction records, masks, input/source revision hashes, archive members and their SHA-256 digests are available. Restore scripts check all members. Automated tests and a two-fixture replay check are included. Neural masks and selected metrics are verified against core/official masks. Full outside-environment retraining remains pending.
- **Readability.** New manuscript and vector plots separate the three-way diagnostic, factorial sensitivity, decision value and architecture audit. Reported counts distinguish candidate fits from selected records and official split checks; no ranking claim.
- **Publication ethics.** Author affiliations, order, CRediT roles, conflicts, funding, sharing rights, final disclosure and archival DOI cannot be fabricated. Authors must verify them and independently review the paper before submission. No submission has been made.

## Residual risks

An editor can still judge this diagnostic contribution insufficiently novel for KAIS; ten named benchmarks are not universal evidence. Neural sensitivity is narrower than the core experiment, training recipes are harmonized rather than official leaderboard replications, and the null policy adds no consistent practical gain. The manuscript should stand on its transparent diagnostic evidence, not a promise of acceptance.
