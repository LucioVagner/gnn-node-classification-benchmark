# When Beating Randomized Edges Is Not Enough

**A conditional mechanism and matched evaluation of graph propagation — V8 research review artifact (2026-12-30).**

Target: *Knowledge and Information Systems* (KAIS). This repository is a research artifact, not a submitted or accepted publication.

## Research question

Beating a randomized graph is not equivalent to beating raw node attributes. Let F0 be the raw classifier's test macro-F1, Fo the observed-filter score, and Fn the mean randomized-filter score. The paired diagnostic is B = Fo − F0, E = Fo − Fn, L = F0 − Fn, hence E = B + L. E can be positive when B is negative. The follow-up examines its frequency, practical magnitude, sensitivity to the null family, and whether null validation evidence improves model selection beyond existing graph-signal diagnostics.


## Verified V7 extension: fixed-mask neural seed and tuning sensitivity

The [V7 protocol](docs/V7_PROTOCOL.md) was frozen before the new fits ([7fc67eb](https://github.com/LucioVagner/gnn-node-classification-benchmark/commit/7fc67eb693981d9ef8c769d60902894b9899a0de)). All 85 prespecified graph/model/seed cases, 2,490 candidate fits and 535 selected-condition records (two nested winners per condition) completed the data, mask, control-hash, prediction and selection audit. The separate local re-executions of Texas MLP and c-IGNN seed 43 both matched within the documented tolerance. 107/107 restricted seed-42 predictions and 107/107 validation predictions were exactly identical to V6; maximum absolute score difference 0.000000 pp.

| Learner | Units | Seed cases | B (pp) | E-degree (pp) | E-edge-count (pp) | Seed-mean reversals d/u | All-five d/u |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 5 | 25 | -0.89 | +18.14 | +19.54 | 0/0 | 0/0 |
| GPR-GNN | 5 | 25 | +1.70 | +15.47 | +18.38 | 0/0 | 0/0 |
| SGFormer | 5 | 25 | +4.85 | +7.05 | +7.51 | 2/2 | 0/0 |
| c-IGNN | 2 | 10 | +4.09 | +5.26 | +9.12 | 0/0 | 0/0 |

Strict reversals in expanded-grid seed-mean contrasts: 2/17 degree and 2/17 edge-count (restricted grid: 2/17 and 2/17). In all five seeds: 0/17 and 0/17; both margins above 5 pp on every seed: 0/17 and 0/17. At individual-seed level: 14/85 and 11/85 strict reversals, none exceeding both five-point margins. No expanded-grid unit reverses across all five seeds. The seed-mean reversal units change from MLP/Actor and SGFormer/Texas (restricted) to SGFormer/Actor and SGFormer/Texas (expanded); the evidence does not establish initialization-robust reversals. Expanded selection used an added profile in 136/535 conditions; expanded and restricted reversal indicators agree in 80/85 and 78/85 seed cases. The observed author-code model underperforms same-mask, same-seed raw MLP in 13/60 cases; not capacity-matched. Do not pool V7 cases with earlier masks or treat seeds as independent graphs. The intervals are conditional on the first published mask and fixed controls.

- [Summary tables](results/v7_summary/), [stage protocol](docs/V7_PROTOCOL.md), [archive manifest](archive/v7-neural.manifest.json), [audit](docs/V7_VERIFICATION.log), [37 tests](docs/V7_TESTS.log), [local replay](docs/V7_REPLAY.log), [cache-isolation execution note](docs/V7_EXECUTION_NOTE.md).
- [Literature audit](docs/V8_LITERATURE_AUDIT.md), [Portuguese guide](docs/GUIA_V8_PT.md), [three simulated reviewer responses](docs/RESPONSE_TO_SIMULATED_REVIEW_V8.md).
- V8 is the final author-review manuscript, not an accepted or submitted paper.

### Verify and independently rerun V7

Use the pinned V5/V6 dependencies and data fetch commands below.

```bash
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m scripts.restore_v6
python -m scripts.restore_v7
python -m scripts.verify_v7_archive
python -m scripts.replay_v7
python -m scripts.analyze_v7 --data data
python -m scripts.make_v7_tables
```

To rerun rather than verify archived records (requires pinned upstream dependencies):

```bash
for graph in Cora CiteSeer Actor Texas Chameleon-filtered; do
  for model in MLP GPR-GNN SGFormer; do
    for seed in 42 43 44 45 46; do
      python -m scripts.run_v7 --data data --dataset "$graph" --model "$model" --seed "$seed" --out replay/v7_neural
    done
  done
done
for graph in Texas Chameleon-filtered; do
  for seed in 42 43 44 45 46; do
    python -m scripts.run_v7 --data data --dataset "$graph" --model c-IGNN --seed "$seed" --out replay/v7_neural --cache replay/v7-ignn-cache
  done
done
```

The audit requires V6 records for prefix comparisons. Copy the restored V6 official/author blocks into the fresh analysis root to assess a rerun. CI includes a fresh Texas MLP seed-43 fit; the [completed CI reproduction](docs/V7_CI_REPORT.md) reports exactly matching predictions for all 14 condition/grid winners, with zero test-F1 difference. Check the run's reported prediction agreement, not only the pass/fail badge. Independently executed results can differ across software/hardware. The local re-execution fixtures do not substitute for independent human verification.

## Verified V6 extension (separate from V5)

The [V6 protocol](docs/V6_PROTOCOL.md) was committed before the new outcomes ([387f8d2](https://github.com/LucioVagner/gnn-node-classification-benchmark/commit/387f8d2f59dec811e0c35804565afe9b69946184)), after inspecting V5. It adds an exact conditional Gaussian prototype calculation, an explicit eight-node same-degree counterexample, 96 fresh synthetic graphs, and published masks on eight benchmarks (including new Actor, Texas and Chameleon-filtered). The combined study covers thirteen real graph identities, without pooling the stages as independent observations.

| V6 block | Count |
|---|---:|
| Independent generated graphs | 96 |
| Graph-condition expected probabilities | 960 |
| Paired feature-draw evaluations | 61,440 |
| Published LR masks | 18 |
| Published MLP masks | 11 |
| Author-code model-mask cases | 28 |
| Candidate fits (LR / MLP / author classes) | 972 / 308 / 336 |
| Total new candidate fits | 1,616 |
| Verified graph/model records | 25 |
| Tests | 32 |

Conditional accuracy verification: mean absolute discrepancy 0.233 pp; 22/96 degree-null and 21/96 edge-count-null strict reversals; neither family has any above 5 pp in both directions. The finite constructed degree-preserving witness gives 92.14% raw, 81.45% observed and 50% control expected accuracy at delta=2. This is not a claim about learned macro-F1.

Official-mask LR: 5/18 strict reversals for each control family; 0 degree and 2 uniform exceed both five-point margins. MLP: 3/11 in each family. GPR-GNN, SGFormer and c-IGNN: respectively 1/11, 3/11 and 0/6 strict degree-null reversals (4/28 total); 6/28 uniform-null reversals. The author-code classes use common finite tuning profiles, not the original publication recipes. Identity removes explicit edges, not SGFormer global attention. No LR convergence warning was recorded. All 25 specified graph/model records passed the mask, prediction and selection audit.

- [V6 summary tables](results/v6_summary/), [verification log](docs/V6_VERIFICATION.log), [test log](docs/V6_TESTS.log), [replay log](docs/V6_REPLAY.log).
- [Theory archive manifest](archive/v6-theory.manifest.json), [official-mask archive manifest](archive/v6-official.manifest.json).
- [V6 simulated referee response](docs/RESPONSE_TO_SIMULATED_REVIEW_V6.md), [Portuguese guide](docs/GUIA_V6_PT.md).
- Pinned additional data inputs: [data_v6_manifest.json](data_v6_manifest.json).

### Reproduce V6

Set up Python as in the V5 instructions below. Restore all records and re-execute two theory fixtures:

```bash
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m scripts.restore_v6
python -m scripts.replay_v6_theory
python -m scripts.download_data
python -m scripts.download_extra
python -m scripts.download_v5
python -m scripts.download_v6
python -m scripts.analyze_v6 --data data
python -m scripts.make_v6_tables
```

For new independent executions, create a separate output root. Use the same pinned source and dependencies (including the optional upstream dependencies below):

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m scripts.run_v6_theory --shard "$shard" --out replay/v6_theory
done
for graph in Cora CiteSeer PubMed Roman-empire Minesweeper Actor Texas Chameleon-filtered; do
  python -m scripts.run_v6_official --data data --dataset "$graph" --model LR --out replay/v6_official
done
for graph in Cora CiteSeer Actor Texas Chameleon-filtered; do
  python -m scripts.run_v6_official --data data --dataset "$graph" --model MLP --out replay/v6_official
  for model in GPR-GNN SGFormer; do
    python -m scripts.run_v6_upstream --data data --dataset "$graph" --model "$model" --out replay/v6_author
  done
done
for graph in Texas Chameleon-filtered; do
  python -m scripts.run_v6_upstream --data data --dataset "$graph" --model c-IGNN --cache replay/v6-fresh-ignn-cache --out replay/v6_author
done
python -m scripts.analyze_v6 --data data --results replay
```

The Roman-empire LR block was completed as separate independent conditions using `scripts.run_v6_roman_parts` and merged after confirming identical partitions. The duplicate sequential attempt was stopped and excluded from archived fits. Worker wall times are summed, not treated as elapsed latency. Reproduced neural results may vary across platforms.

## Verified core V5 result

| Follow-up design | Count |
|---|---:|
| Named benchmarks | 10 (2 new to the study) |
| New independent factorial graphs | 288 (192 plain + 96 degree-heterogeneous) |
| Matched core cases | 696 |
| Selected core classifier records | 7,440 |
| Core candidate fits | 14,880 |
| MLP / official-split candidate fits | 2,484 |
| Author-code candidate fits | 162 |
| All V5 candidate fits | 17,526 |
| Automated tests | 27 |

- Degree-null sign reversal (E > 0, B < 0): **147/696** cases, or 147/537 positive edge contrasts; 34 cases have both signed magnitudes above 5 pp.
- Edge-count-only null: 134 reversals; 80 cases change edge-contrast sign relative to the degree-preserving comparator.
- CiteSeer 20/10 labels: B ≈ −2.0 pp, E ≈ +27.6 pp, L ≈ +29.6 pp.
- Binary Gate75 relative to ordinary validation selection: −0.83 pp benchmark, −0.25 pp plain SBM, −0.01 pp degree-heterogeneous. No consistent incremental gain from null evidence after transfer calibration.
- NTV and NSV from Luan et al. (2024) are implemented and compared on prediction outcomes. Available-label NSV is undefined in 34/120 benchmark cases under the scarce-label protocol.
- Two benchmark graph identities not used in development (Amazon-Computers and Coauthor-CS), and all V5 synthetic graph realizations, are new. Familiar graph masks can overlap with earlier masks. Results are conditional on the studied pipelines and panels.

The earlier four-representation V4 experiment and compact V3 architecture results are preserved as development and historical material. V5 matched nonlinear and upstream model-class comparisons are reported separately from the 14,880 core fits. We do not claim a leaderboard replication, a new GNN architecture, causal identification, or a population-wide advantage.

## V5 historical artifact

- [V5 frozen protocol](docs/V5_PROTOCOL.md) — committed before follow-up fitting.
- [Optional c-IGNN author-code protocol](docs/V5_IGNN_AUDIT.md).
- [V5 summaries](results/v5_summary/) — graph-level, case-level (cases.csv.gz) and policy comparisons; exact raw records are available by restoring the lossless checked archives.
- [Manuscript PDF](manuscript/kais/main.pdf), [LaTeX](manuscript/kais/main.tex), generated tables and figures.
- [Response to simulated reviews](docs/RESPONSE_TO_SIMULATED_REVIEW_V5.md).
- [Portuguese guide](docs/GUIA_V5_PT.md).
- Pinned dataset and upstream-source manifests: data_manifest.json, data_extra_manifest.json, data_v5_manifest.json. Third-party raw inputs and author code are fetched from their pinned upstream repositories, not redistributed.
- Prior result records and protocols remain in the repository. V4 predictions are the only development targets used for the V5 calibration.

## Reproduce V5

Python 3.12, CPU. One-thread execution reduces platform-dependent parallel variation. From the repo root:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-study.txt
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m scripts.restore_v5
python -m scripts.replay_v5
```
The core replay verifies two independently executed synthetic fixtures against archived records, excluding resource measurements. To rerun all empirical analyses, fetch the inputs:
```bash
python -m scripts.download_data
python -m scripts.download_extra
python -m scripts.download_v5
# Recalculate metrics/decisions from archived predictions.
python -m scripts.analyze_v5 --data data
python -m scripts.verify_v5_neural --data data
python -m scripts.make_v5_tables
```
To regenerate the fresh core records in a separate location:
```bash
for graph in Cora CiteSeer PubMed Roman-empire Amazon-ratings Minesweeper Tolokers Questions Amazon-Computers Coauthor-CS; do
  python -m scripts.run_v5 --data data --dataset "$graph" --out replay/v5
done
for shard in 0 1 2 3 4 5 6 7; do
  python -m scripts.run_v5 --data data --shard "$shard" --out replay/v5
done
```
Nonlinear and official split checks:
```bash
for graph in Cora CiteSeer PubMed Roman-empire Amazon-ratings Minesweeper Tolokers Questions Amazon-Computers Coauthor-CS; do
  python -m scripts.run_v5_mlp --data data --dataset "$graph" --out replay/v5_neural
done
for shard in 0 1 2 3; do
  python -m scripts.run_v5_mlp --data data --shard "$shard" --out replay/v5_neural
done
```
Upstream model classes (optional additional dependencies). Use the installed torch 2.5.0 CPU wheels; do not upgrade torch implicitly. The upstream IGNN package declares audio/vision deps that are unused by the evaluated graph path.
```bash
pip install --no-index --find-links https://data.pyg.org/whl/torch-2.5.0+cpu.html torch_sparse==0.6.18+pt25cpu torch_scatter==2.1.2+pt25cpu
pip install --no-deps -r requirements-v5-upstream.txt
for graph in Cora CiteSeer Roman-empire Amazon-ratings; do
  for model in GPR-GNN SGFormer; do
    python -m scripts.run_v5_upstream --data data --dataset "$graph" --model "$model" --out replay/v5_upstream
  done
done
python -m scripts.run_v5_ignn --data data --out replay/v5_upstream --cache replay/fresh-ignn-cache
```
The IGNN cache must be a fresh or exclusively script-generated directory. The original upstream class/forward code is byte-verified, but the external harness uses this study's masks, profile grid and validation metric instead of the published recipe. For a full replay analysis, assemble the replay outputs under a fresh results root with the historical V4 development records and run the analysis script using its --results parameter. Timings are descriptive and CPU/platform differences can affect floating-point scores.

## Responsible release

Author identities, contributor roles, funding, competing interests, affiliations, licensing, DOI and the final AI disclosure require verification and approval. No license is granted by this review artifact beyond applicable law and any separately licensed upstream material. The manuscript is not ready for unverified authorship declarations or submission without independent author review.
