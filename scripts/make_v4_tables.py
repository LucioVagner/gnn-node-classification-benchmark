from pathlib import Path
import pandas as pd
R=Path("results/v4_summary");O=Path("manuscript/kais")
def table(name,header,rows,cols):
    (O/name).write_text("\\begin{tabular}{"+cols+"}\n\\toprule\n"+header+r" \\"+"\n\\midrule\n"+"\n".join(" & ".join(map(str,r))+r" \\" for r in rows)+"\n\\bottomrule\n\\end{tabular}\n")
g=pd.read_csv(R/"graphs.csv");g=g[~g.synthetic]
table("v4_graph_table.tex","Dataset & Nodes & Edges & Features & Classes & $h$",[[r.dataset,f"{r.nodes:,}",f"{r.edges:,}",r.features,r.nclasses,f"{r.homophily:.3f}"] for r in g.itertuples()],"lrrrrr")
d=pd.read_csv(R/"benchmark_contrasts.csv");rows=[]
for graph,grp in d.groupby("graph"):
    a=grp.set_index("train")
    rows.append([graph,f"{a.loc[5,'net']*100:+.1f}",f"{a.loc[5,'edge']*100:+.1f}",f"{a.loc[20,'net']*100:+.1f}",f"{a.loc[20,'edge']*100:+.1f}"])
table("v4_benchmark_contrasts.tex","Dataset & $B$ (5) & $E$ (5) & $B$ (20) & $E$ (20)",rows,"lrrrr")
s=pd.read_csv(R/"selection_summary.csv")
table("v4_selection.tex","Group & Train & Raw & Hop1 & Hop2 & Concat & Val & Gate & Margin & Oracle & G/T/L",[[r.kind.capitalize(),r.train,*[f"{getattr(r,k)*100:.1f}" for k in ["raw","hop1","hop2","concat","validation","gate75","margin","oracle"]],f"{int(r.gain)}/{int(r.tie)}/{int(r.loss)}"] for r in s.itertuples()],"llrrrrrrrrl")
n=pd.read_csv(R/"cignn_summary.csv")
table("v4_cignn.tex","Condition & Macro-F1 (SD) & Accuracy & Largest class",[[r.condition,f"{r.macro_f1*100:.1f} ({r.sd*100:.1f})",f"{r.accuracy*100:.1f}",f"{r.max_pred_share*100:.1f}"] for r in n.itertuples()],"lrrr")
