# Response to simulated reviewer comments — V4

This is a response to a simulated internal review, not an actual journal decision.

| Comment | Action | Remaining limitation |
|---|---|---|
| 1: Novelty and related work | Added specific Luan, Platonov, Faber and Rahimi comparisons; narrowed contribution to paired empirical diagnostics and evaluation of a selection rule | No assertion of first-ever null gate or guaranteed novelty |
| 2: Incremental utility | Prespecified Gate75 and conventional, fixed and margin-only comparators across 256 matched cases | Only +0.13 pp, 11 gains and 10 losses; no superiority claim |
| 3: Synthetic graphs | 48 factorial generated graphs, independently varied target within-class share, feature signal and expected degree | Generator simplified, four independent graphs/cell |
| 4: Architecture comparison | Kept V3 comparisons explicitly exploratory; central contribution no longer leaderboard | No new architecture |
| 5: c-IGNN collapse | Verified 4,999/5,000 class-1 predictions; executed 144 candidate fits in four conditions, six profiles, three fresh masks and two seeds | Multiple protocol changes; no single-cause identification |
| 6: Hyperparameters | Expanded targeted c-IGNN/MLP search and same-architecture identity/rewired controls; inspected the official IGNN commit 7a1bb0adb3ccb78e193276e181cbf8d2090ed61f | Full official repository depends on torch_sparse, the_utils and other components not present; no comprehensive modern-model tuning |
| 7: Data breadth | Added Minesweeper, Tolokers and Questions, plus 48 new generated graphs | Not all suggested datasets; not all domains |
| 8: Label scarcity | Five/twenty fitting labels per class and five/ten validation labels per class | Stratified selection differs from natural labeling |
| 9: Repetitions | Ten new mask seeds per named benchmark, two neural seeds; four generated graphs per factorial cell | Masks may overlap, correlated budgets, not independent graph draws |
| 10: Nulls | Eight degree-preserving nulls per named benchmark, four per synthetic graph | Finite double-swap chain; not uniform-null proof |
| 11: Repository | Reproducible code, archive, citation metadata, tests, report, results | Open-source license and author list pending contributor verification; no DOI |
| 12: Data provenance | Verified dataset bytes against upstream immutable Git blobs and SHA256 | Clean independent full retraining outside this environment remains pending |
| 13: Manuscript organization | Rewritten around paired diagnostics and incremental value of Gate75; V3 preserved | Needs human authors' scientific verification |
| 14: Declarations | Clearly marked pending real author details, funding and competing interests; documented AI assistance and repo URL | Must be completed by actual authors before submission |

No acceptance or superiority is claimed. The choice rule has negligible incremental mean benefit; this negative result is explicitly retained.
