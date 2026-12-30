# Verified CI reproduction of V7 (2026-12-30)

- Result commit: ebd1e00a201d5fda4bc91d836b8c4006229b3d80
- Workflow: https://github.com/LucioVagner/gnn-node-classification-benchmark/actions/runs/52698500666
- Job: https://github.com/LucioVagner/gnn-node-classification-benchmark/actions/runs/52698500666/job/163091937877
- Workflow conclusion: success.
- 37 automated tests passed in CI. Restorations and archived fixture verification succeeded.
- After re-fetching the pinned V6 inputs in CI, the actual Texas MLP seed-43 training ran again. All 14 condition/grid winner predictions agreed exactly with the archived results, all validation predictions and chosen profiles matched, and the maximum absolute test macro-F1 difference was zero.

This is a fresh automated execution on one specified model/graph/seed, not independent replication by a different researcher and not evidence of generality of the scientific effect. The author-review PDF and source bundle were prepared before this workflow completed, so their checklist leaves inspection of the CI run to the authors. The linked workflow and this record supply that evidence.

## Output from the workflow

```json
{
  "n": 14,
  "all_exact_test_predictions": true,
  "max_abs_test_delta": 0,
  "min_prediction_agreement": 1,
  "records": [
    {
      "condition": "raw",
      "control_seed": null,
      "grid": "restricted",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "raw",
      "control_seed": null,
      "grid": "expanded",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "original",
      "control_seed": null,
      "grid": "restricted",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "original",
      "control_seed": null,
      "grid": "expanded",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "concat",
      "control_seed": null,
      "grid": "restricted",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "concat",
      "control_seed": null,
      "grid": "expanded",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "degree",
      "control_seed": 9301,
      "grid": "restricted",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "degree",
      "control_seed": 9301,
      "grid": "expanded",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "degree",
      "control_seed": 9302,
      "grid": "restricted",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "degree",
      "control_seed": 9302,
      "grid": "expanded",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "uniform",
      "control_seed": 9401,
      "grid": "restricted",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "uniform",
      "control_seed": 9401,
      "grid": "expanded",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "uniform",
      "control_seed": 9402,
      "grid": "restricted",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    },
    {
      "condition": "uniform",
      "control_seed": 9402,
      "grid": "expanded",
      "test_delta": 0,
      "test_prediction_agreement": 1,
      "validation_prediction_agreement": 1,
      "same_profile": true
    }
  ]
}
```
