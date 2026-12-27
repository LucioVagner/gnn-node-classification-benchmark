# When Do Edges Help?
**Degree-preserving diagnostics and null-guided representation selection under scarce node labels**

Research artifact, V4 review (2026-12-27). Target journal: Knowledge and Information Systems (KAIS). This is a research draft, not a submitted or accepted paper.

## Research question

A graph model can outperform a randomized graph and still perform worse than a feature-only model. We separately measure the net value of graph propagation (original versus raw attributes) and the value of the observed edge arrangement (original versus degree-preserving null). V4 asks whether a null-aware validation rule (Gate75) actually adds predictive value to ordinary validation-based selection.

## Measured results

| V4 scope | Count |
|---|---:|
| Named benchmark graphs | 8 |
| New factorial synthetic graphs | 48 |
| Paired graph/split/budget cases | 256 |
| Selected classifier records | 6,016 |
| Classifier candidate fits | 12,032 |
| Selected neural audit records | 24 |
| Neural candidate fits | 144 |
| Unit tests passed | 21 |

CiteSeer at 20 training/10 validation labels per class: mean two-hop net benefit -2.7 percentage points (pp) macro-F1, versus +27.0 pp against the mean degree-preserving random graph score. The same direction pattern occurs on 39/160 named benchmark and 20/96 factorial synthetic cases. These are dependent descriptive cases, not population prevalence estimates.

Gate75 versus conventional validation: **+0.13 pp mean difference**, 11 improvements, 235 ties, 10 losses. The gate is not convincingly superior; a negative-control ensemble is principally a diagnostic in this study. See the manuscript and [verified summaries](results/v4_summary/).

![Gate75 differences](results/v4_summary/gate_benchmark.png)

The V3 compact c-IGNN predicted the same class in 4,999/5,000 Amazon-ratings test instances. Under the revised V4 protocol (new splits and val labels, six profiles, two model seeds), the original graph variant reached 20.4% macro-F1 and predicted all five classes in each of six selected cases. Identity variant 19.0%, rewired 18.8%, MLP 18.7%. Multiple elements of the training protocol changed; no isolated architecture gain is claimed.

![Synthetic contrasts](results/v4_summary/synthetic_factorial.png)

## Artifact layout

- `benchmark/`, `scripts/`, `tests/`: implemented diagnostics, historical architecture comparisons, selection policy, reproducibility/audit scripts.
- `results/v4/`: 56 compressed JSON graph records; contains exact train/validation/test indices, candidate validation scores, selected validation/test predictions, null metadata and policies.
- `results/v4_cignn_audit.json.gz`: exact V3 collapse audit and 24 newly selected neural records.
- `results/v4_summary/`: machine-readable tables, verification outputs and plots.
- `results/verified/`: historical V3 aggregates and figures.
- `archive/`: lossless historical V3 raw experiment archive split into checked parts; restore with `python -m scripts.restore_v3`.
- `manuscript/kais/`: V4 manuscript, LaTeX source, generated tables and figures. The unmodified Springer class files are available from [Springer Nature LaTeX author support](https://www.springernature.com/gp/authors/campaigns/latex-author-support); not redistributed in this public repository. The separate Overleaf package includes the original template.
- `docs/`: fixed V4 protocol, response to simulated review, notes in Portuguese, provenance and logs.
- `data_manifest.json`, `data_extra_manifest.json`: pinned upstream sources and hashes. Raw benchmark datasets are obtained upstream, not redistributed.

## Reproduce in a clean Linux environment

Python 3.12. CPU dependencies are pinned.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-study.txt
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m scripts.download_data
python -m scripts.download_extra
python -m scripts.restore_v3
python -m scripts.verify_v4 --data data --extra data-extra --results results
python -m scripts.make_v4_tables
```

For independent replay (keep published results unchanged):

```bash
for graph in Cora CiteSeer PubMed Roman-empire Amazon-ratings Minesweeper Tolokers Questions; do
  python -m scripts.run_v4 --dataset "$graph" --data data --extra data-extra --output replay/v4
done
for shard in 0 1 2 3; do
  python -m scripts.run_v4 --synthetic-shard "$shard" --data data --extra data-extra --output replay/v4
done
# Neural audit also needs V3 predictions, restored above.
mkdir -p replay/modern
cp -a results/modern/Amazon-ratings replay/modern/
python -m scripts.audit_cignn_v4 --data data --results replay
python -m scripts.verify_v4 --data data --extra data-extra --results replay
```

Historical V3 protocol: [docs/MODERN_PROTOCOL.md](docs/MODERN_PROTOCOL.md). Current pre-run V4 design: [docs/V4_PROTOCOL.md](docs/V4_PROTOCOL.md). Details of the new code, limitations and classification metrics are explained in [Portuguese](docs/GUIA_V4_PT.md).

## Responsible release

Authors and contributor roles, affiliations, funding, conflicts, licenses and further AI assistance require confirmation before journal submission. No author order, accepted publication, DOI, statistical superiority or universal architecture ranking is asserted. The current review artifact uses compact independent implementations of modern models and explicitly distinguishes them from official training recipes. See [LICENSE_PENDING.md](LICENSE_PENDING.md) and [docs/NOTICE.md](docs/NOTICE.md).
