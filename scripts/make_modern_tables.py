"""Generate the architecture comparison tables from the verified extension CSVs."""
import argparse
import csv
from pathlib import Path

DATASETS=("Cora","CiteSeer","PubMed","Roman-empire","Amazon-ratings")
MODELS=("MLP","GCN","GraphSAGE","GPR-GNN","SGFormer","c-IGNN")

def load(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))

def comparison_table(rows):
    d={(r["dataset"],r["model"]):r for r in rows if r["regime"]=="original"}
    result=[r"\begin{table}[htbp]",r"\centering",
        r"\caption{Six neural architectures selected using the same two validation profiles: test macro-F1 in percent, mean (sample SD), five paired masks. Modern architectures are compact paper-equation implementations.}",
        r"\label{tab:modern}",r"\scriptsize\setlength{\tabcolsep}{2.2pt}",r"\begin{tabular}{lrrrrr}",
        r"\toprule",r"Model & Cora & CiteSeer & PubMed & Roman-empire & Amazon-ratings\\",r"\midrule"]
    for model in MODELS:
        cells=[f'{float(d[ds,model]["macro_f1_mean_pct"]):.1f} ({float(d[ds,model]["macro_f1_sd_pct"]):.1f})' for ds in DATASETS]
        result.append(" & ".join([model,*cells])+r"\\")
    return "\n".join(result+[r"\bottomrule",r"\end{tabular}",r"\end{table}"])

def contrast_table(rows):
    d={(r["dataset"],r["model"]):r for r in rows}
    result=[r"\begin{table}[htbp]",r"\centering",
        r"\caption{Paired extension contrasts (percentage points, mean (sample SD)). $U_m$: original model minus validation-selected MLP; $E_m$: original minus degree-preserving rewired variant. Each cell summarizes five matched splits. SGFormer is not randomized in this extension.}",
        r"\label{tab:moderncontrast}",r"\scriptsize\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{llrrr}",r"\toprule",r"Dataset & Model & $U_m$ & $E_m$ & Positive $U_m/E_m$\\",r"\midrule"]
    for dataset in DATASETS:
        for model in ("GPR-GNN","SGFormer","c-IGNN"):
            r=d[dataset,model]
            u=f'{float(r["vs_mlp_mean_pp"]):+.1f} ({float(r["vs_mlp_sd_pp"]):.1f})'
            e=f'{float(r["vs_null_mean_pp"]):+.1f} ({float(r["vs_null_sd_pp"]):.1f})' if r["vs_null_mean_pp"] else "---"
            pos=f'{r["vs_mlp_positive"]}/{r["vs_null_positive"] or "---"}'
            result.append(" & ".join([dataset,model,u,e,pos])+r"\\")
    return "\n".join(result+[r"\bottomrule",r"\end{tabular}",r"\end{table}"])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path("results/verified"))
    p.add_argument("--out",type=Path,default=Path("results/verified"))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/"modern_comparison_table.tex").write_text(comparison_table(load(a.results/"modern_summary.csv"))+"\n")
    (a.out/"modern_contrast_table.tex").write_text(contrast_table(load(a.results/"modern_contrasts.csv"))+"\n")

if __name__=="__main__": main()
