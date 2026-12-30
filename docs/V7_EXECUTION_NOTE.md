# Execution note: scheduling and cache isolation

During the fixed V7 run, two prespecified Texas c-IGNN cases (seeds 46, 45) were completed ahead of the queue in a spare worker. The main runner skipped their existing output files. The spare worker had begun seed 44 shortly before the main runner scheduled the same key, so both briefly accessed the seed-44 cache. The duplicate worker was interrupted before it produced a result. No outcome-dependent case choice was made.

To verify that shared cache access did not alter the completed seed-44 case, it was independently re-executed with the same pinned sources, same profile grid, and a fresh, separate cache and output directory. The resulting non-resource records match the main archived run within the prespecified numeric tolerance (absolute tolerance 1e-7; all integer predictions, profile selections and other nonnumeric fields exact). The extra re-execution file is retained at `results/v7_cache_incident/Texas-c-IGNN-44.json.gz`; it is not part of the prespecified counts or the two planned replay fixtures. The interrupted duplicate is not counted as an archived candidate fit.

Verification command:
```python
from scripts.replay_v7 import compare
from scripts.run_v5 import read
from pathlib import Path
f = "Texas-c-IGNN-44.json.gz"
compare(read(Path("results/v7_neural") / f), read(Path("results/v7_cache_incident") / f))
```

Result: Cache-isolation incident re-execution verified: Texas c-IGNN seed 44 non-resource records match (atol 1e-7).
56102e5d1f131f8fa6265f0755eb4be2138fba3def8fd496e3f0a9e65731fda4  results/v7_cache_incident/Texas-c-IGNN-44.json.gz
