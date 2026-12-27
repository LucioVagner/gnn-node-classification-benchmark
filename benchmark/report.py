"""Summarize completed runs; distinct split variation and initialization variation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def table_rows(root):
    for path in sorted(root.rglob("*.json")):
        row = json.loads(path.read_text())
        if row.get("schema_version") != 1:
            continue
        yield {
            **{k: row[k] for k in ("dataset", "model", "protocol", "mode", "split_seed",
                                  "model_seed", "labels_per_class", "mask_sha256")},
            "device": row["hardware"]["device"], "threads": row["hardware"]["threads"],
            "n_train": row["n_train"], **row["test"],
            "selected_fit_seconds": row["selected"]["fit_seconds"],
            "selection_seconds": row["selection_seconds"],
            "inference_seconds_median": row["inference_seconds_median"],
            "rss_peak_mib": row["process_rss_peak_mib"],
            "rss_delta_mib": row["process_rss_delta_mib"],
        }


def holm(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.maximum.accumulate((len(pvalues) - np.arange(len(pvalues))) * pvalues[order])
    output = np.empty(len(pvalues))
    output[order] = np.minimum(adjusted, 1)
    return output


def summarize(df):
    keys = ["dataset", "protocol", "mode", "labels_per_class", "device", "threads", "model"]
    measure = ["accuracy", "macro_f1", "selected_fit_seconds", "selection_seconds",
               "inference_seconds_median", "rss_peak_mib", "rss_delta_mib"]
    # Do not treat multiple optimization seeds on the same data split as independent splits.
    per_split = df.groupby(keys + ["mask_sha256"], dropna=False)[measure].mean().reset_index()
    summary = per_split.groupby(keys, dropna=False)[measure].agg(["mean", "std", "count"])
    summary.columns = ["_".join(col) for col in summary.columns]
    return per_split, summary.reset_index()


def compare(df, references=("GCN", "GraphSAGE"), alternatives=("Node2Vec-RF", "Combined-RF",
                                                               "Features-RF", "SGC-LogReg")):
    keys = ["dataset", "protocol", "mode", "labels_per_class", "device", "threads"]
    rows = []
    for group, part in df.groupby(keys, dropna=False):
        # Require one record per model on each matched mask and model seed.
        ids = ["mask_sha256", "model_seed"]
        wide = part.pivot(index=ids, columns="model", values="macro_f1")
        for ref in references:
            for alt in alternatives:
                if ref not in wide or alt not in wide:
                    continue
                matched = wide[[ref, alt]].dropna()
                if matched.empty:
                    continue
                # Across fixed splits: descriptive run-seed variation only; no generalization p-value.
                diff = (matched[alt] - matched[ref]).groupby(level="mask_sha256").mean()
                pvalue = None
                if len(diff) >= 5:
                    pvalue = 1.0 if np.allclose(diff, 0) else float(wilcoxon(diff).pvalue)
                rows.append(dict(zip(keys, group)) | {
                    "reference": ref, "alternative": alt, "matched_splits": len(diff),
                    "matched_runs": len(matched),
                    "delta_macro_f1_alt_minus_ref": float(diff.mean()),
                    "wilcoxon_p_uncorrected": pvalue,
                })
    result = pd.DataFrame(rows)
    if not result.empty:
        valid = result.wilcoxon_p_uncorrected.notna()
        result["holm_p"] = np.nan
        if valid.any():
            result.loc[valid, "holm_p"] = holm(result.loc[valid, "wilcoxon_p_uncorrected"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="One stage directory, not mixed stages.")
    p.add_argument("--output", type=Path, default=Path("results/reports"))
    a = p.parse_args()
    df = pd.DataFrame(table_rows(a.input))
    if df.empty:
        p.error("No completed experimental runs found.")
    dedup = ["dataset", "model", "protocol", "mode", "labels_per_class", "device", "threads",
             "mask_sha256", "model_seed"]
    if df.duplicated(dedup).any():
        p.error("Duplicate matched run keys. Provide a single stage and hardware configuration.")
    a.output.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.output / "runs.csv", index=False)
    per_split, summary = summarize(df)
    per_split.to_csv(a.output / "per_split.csv", index=False)
    summary.to_csv(a.output / "summary.csv", index=False)
    compare(df).to_csv(a.output / "paired_comparisons.csv", index=False)
    # Fixed-public split mean and SD describe seeds only, not variation over data splits.
    raw = df.groupby(["dataset", "model", "protocol", "mode", "labels_per_class", "device", "threads"],
                     dropna=False)[["accuracy", "macro_f1"]].agg(["mean", "std", "count"])
    raw.columns = ["_".join(col) for col in raw.columns]
    raw.reset_index().to_csv(a.output / "descriptive_runs.csv", index=False)
    print(f"Summarized {len(df)} completed runs; check planned versus observed cells before publication.")


if __name__ == "__main__":
    main()
