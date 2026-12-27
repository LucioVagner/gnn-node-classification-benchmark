"""Compose the updated manuscript from the previous review source and verified CSVs."""
import argparse
import csv
import re
from pathlib import Path
from scripts.make_modern_tables import comparison_table, contrast_table

def read(p):
    with p.open(newline="") as f: return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",type=Path,required=True)
    ap.add_argument("--results",type=Path,default=Path("results/verified"))
    ap.add_argument("--out",type=Path,default=Path("manuscript/kais/main.tex"))
    a=ap.parse_args()
    s=a.base.read_text()
    summaries=read(a.results/"modern_summary.csv")
    contrasts=read(a.results/"modern_contrasts.csv")
    records=read(a.results/"modern_runs.csv")
    assert len(records)==200 and len(summaries)==40 and len(contrasts)==15
    sc={(r["dataset"],r["model"],r["regime"]):r for r in summaries}
    ct={(r["dataset"],r["model"]):r for r in contrasts}
    def f(d,m,reg="original"): return float(sc[d,m,reg]["macro_f1_mean_pct"])
    def u(d,m): return float(ct[d,m]["vs_mlp_mean_pp"])
    def e(d,m): return float(ct[d,m]["vs_null_mean_pp"])
    new_winners=sum(r["selected_source"]=="new_fit" for r in records)
    old_winners=len(records)-new_winners
    new_classics=new_winners-125
    abstract=(
      "Graph neural networks combine node attributes with relational structure, but the value of observed edges need not equal the benefit of smoothing over a feature-only classifier. "
      "We separate these quantities through paired contrasts between raw attributes, fixed propagation and degree-preserving rewiring, holding the downstream classifier family and regularization grid constant. "
      "Five graphs are evaluated on matched partitions with 20 training labels per class. "
      "CiteSeer two-hop propagation underperforms raw attributes by 3.4 macro-F1 percentage points despite outperforming its randomized counterpart by 28.5 points. "
      "On Roman-empire, two-hop smoothing loses 15.0 points against raw features, whereas concatenating raw and propagated features gains 5.5 points. "
      "An exploratory extension compares six neural architectures under two common validation-selected profiles, including compact implementations of GPR-GNN, SGFormer and c-IGNN, with degree-preserving controls for two of these models. "
      f"On Cora, GPR-GNN reaches {f('Cora','GPR-GNN'):.1f}\\% macro-F1; "
      f"on Amazon-ratings, c-IGNN reaches {f('Amazon-ratings','c-IGNN'):.1f}\\% compared with {f('Amazon-ratings','MLP'):.1f}\\% for the validation-selected MLP. "
      "The architecture comparison qualifies the fixed-filter observations rather than establishing a universal model ranking. "
      "The artifact retains exact splits, predictions, selection records and executable code.")
    s=re.sub(r"\\abstract\{[^\n]*\}",lambda _:r"\abstract{"+abstract+"}",s,count=1)
    s=s.replace("The study addresses three questions:","The study addresses four questions:")
    rq3=r"\item \textbf{RQ3:} How sensitive are these observations to training-label counts, propagation depth, null-graph realization and neural configurations?"
    s=s.replace(rq3,rq3+"\n"+r"\item \textbf{RQ4:} Under a common neural validation budget, how do adaptive propagation and global attention change the graph-utility comparisons?")
    s=s.replace("and an auditable implementation with saved predictions and split membership.", "an exploratory comparison of more flexible neural architectures including degree-preserving controls, and an auditable implementation with saved predictions and split membership.",1)
    old="We do not propose a replacement benchmark or claim comprehensive comparison against contemporary architectures."
    s=s.replace(old,r"""We do not propose a replacement benchmark or claim comprehensive comparison against contemporary architectures. GPR-GNN \citep{chien} learns a signed polynomial of graph propagation operators. SGFormer \citep{sgformer} combines a linear-complexity global attention layer and a graph branch. The concat variant of inceptive GNN (c-IGNN) \citep{gu} learns distinct transformations at different propagation depths rather than relying on a single aggregated representation. These methods motivate testing the distinction between useful observed edges and net predictive benefit using flexible models as well as fixed smoothing. We do not claim to introduce adaptive graph filtering or the inceptive architecture.""")
    methods=r"""
\subsection{Exploratory comparison with adaptive and attention architectures}
To assess whether the fixed-filter diagnostic is informative beyond conventional message passing, we compare three more flexible architectures against MLP, GCN and GraphSAGE on the same five graphs and exact 20-label/class masks. We implement the cited model equations independently in the shared PyTorch CPU environment; these compact configurations are not reproductions of the authors' full implementations, training recipes or published benchmark scores.

The GPR-GNN implementation \citep{chien} applies a two-layer MLP to attributes to produce class logits $H$, with dropout on input and hidden features, then learns the signed coefficients of $\sum_{k=0}^{5}\gamma_k P^kH$. Coefficients are initialized by truncated personalized PageRank with restart probability 0.1 (last coefficient receives the remaining mass). The c-IGNN implementation follows the concatenation variant of \citet{gu} with $K=3$: each $P^kX$ for $k=0,\ldots,3$ is independently transformed by a bias-free linear layer and ReLU, concatenated, transformed by a ReLU hidden layer, then classified after dropout. This includes the raw node representation and supports separate hop-wise learning.

The SGFormer implementation follows Eqs. 2--4 of \citet{sgformer}. With an initial hidden projection $Z_0$ and linear projections $Q,K,V$, set $\bar Q=Q/\|Q\|_F$ and $\bar K=K/\|K\|_F$. A single-head full-graph attention branch uses
\begin{equation}
T=\frac{V+\bar Q(\bar K^TV)/n}{1+\bar Q(\bar K^T\mathbf{1})/n},
\end{equation}
where division is rowwise. Mix $T$ with $Z_0$ equally, then mix this residual representation equally with a two-layer symmetrically normalized GCN branch and apply a linear classifier. The initial projection and graph hidden layer use ReLU and dropout. This implementation uses no explicit all-pairs attention matrix or extra normalization layers. The global branch can access all node attributes in the transductive setting, but no labels outside the training set enter the prediction function.

All six models share hidden width 32, Adam, weight decay 0.0005, model seed 42, a maximum of 150 epochs and patience 20. The two candidate configurations match the original fixed setting (dropout 0.5, learning rate 0.01) and the previously studied joint alternative (0.25, 0.005). The minimum validation cross-entropy selects the checkpoint within each profile and then selects the profile, with the fixed profile preferred on exact ties. GPR-GNN and c-IGNN are also independently fitted and selected on the same five-swap seed-42 degree-preserving null. We do not randomize the SGFormer global branch in this extension. This is a shared, limited search budget, not architecture-specific tuning or parameter-count matching. For newly fitted candidates, only the selected checkpoint is evaluated on the test labels.

For a model $m$ on split $s$, let $F_s(m,A)$ denote macro-F1 of its selected pipeline on adjacency $A$. We report $U_{m,s}=F_s(m,A)-F_s(\mathrm{MLP})$ and, where a randomized counterpart is evaluated, $E_{m,s}=F_s(m,A)-F_s(m,A_r)$. Unlike $B_s$ and $E_s$ of the same-classifier diagnostic, $U_{m,s}$ also varies the architecture and therefore cannot isolate a smoothing effect; the rewired contrast compares two independently validation-selected pipelines of the same family. Nothing is selected using retrospective full-label homophily.

"""
    s=s.replace(r"\subsection{Metrics and reproducibility}",methods+r"\subsection{Metrics and reproducibility}")
    old_count="The experiment includes 250 primary model/split evaluations, 90 additional label-budget evaluations, 175 validation-selected representation/split evaluations (four candidate fits each), and 90 alternative neural profile evaluations."
    s=s.replace(old_count,old_count+f" The extension includes 150 original-graph selected records and 50 rewired selected records. Among these 200 records, 125 concern the three added architectures and 75 concern the classical neural comparators; {old_winners} predictions are reused from the earlier fixed and robustness runs, and {new_classics} selected classical predictions additionally originate from newly fitted candidates. The earlier fixed and robustness test results had already been inspected, but profile selection in the extension uses only saved or newly measured validation loss. The extension reuses the same masks and is exploratory, not an independent holdout.")
    s=s.replace("All 605 records retain test predictions and truth, exact mask indices and metric values; the diagnostic includes validation candidate scores.", "All 605 original records and 200 extension selection records retain test predictions and truth, exact mask indices and metric values; the diagnostic and extension retain candidate validation scores. New architecture kernels were checked against dense numerical references and finite gradients. A Cora replay of one split for each added architecture reproduced all three selected prediction vectors exactly.")
    # Summarize the complete table rather than report only favorable examples.
    descriptions=[]
    for ds in ("Cora","CiteSeer","PubMed","Roman-empire","Amazon-ratings"):
        old=max(("MLP","GCN","GraphSAGE"),key=lambda m:f(ds,m))
        modern=max(("GPR-GNN","SGFormer","c-IGNN"),key=lambda m:f(ds,m))
        descriptions.append(f"{ds}: {modern} {f(ds,modern):.1f}\\% versus {old} {f(ds,old):.1f}\\%")
    mixed=[(d,m) for d in ("Cora","CiteSeer","PubMed","Roman-empire","Amazon-ratings") for m in ("GPR-GNN","c-IGNN") if u(d,m)<0 and e(d,m)>0]
    mixed_sentence=("An original arrangement advantage despite negative net benefit against the MLP occurs for "
        +"; ".join(f"{m} on {d} ($U_m={u(d,m):+.1f}$, $E_m={e(d,m):+.1f}$)" for d,m in mixed)
        +". These are descriptive mean contrasts in percentage points; they illustrate that a positive arrangement advantage need not guarantee a better predictor than the graph-free baseline.") if mixed else "In these compact adaptive variants the mean contrasts do not reproduce the specific positive-arrangement/negative-net-benefit pattern seen with fixed CiteSeer smoothing; the earlier diagnostic remains evidence about the fixed operator rather than the entire model family."
    results=r"""
\subsection{RQ4: Adaptive propagation and global attention}
Table~\ref{tab:modern} reports the shared two-profile comparison. The highest observed mean among the three added models and among the three conventional comparators, respectively, is as follows: """+"; ".join(descriptions)+r""". These are descriptive maxima within the evaluated configurations, not significance claims or comparisons with the original papers' benchmark settings. A more recent architecture is not automatically preferable under scarce fitting labels.

"""+comparison_table(summaries)+r"""

The results for the randomized variants and the validation-selected MLP are in Table~\ref{tab:moderncontrast}. """+mixed_sentence+r""" This comparison varies model families relative to the MLP and uses separate validation selection for the original and rewired pipelines. Consequently it should complement, not replace, the fixed-representation diagnostic under a common classifier.

"""+contrast_table(contrasts)+r"""

\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{modern_contrasts.pdf}
\caption{Paired macro-F1 differences for GPR-GNN and c-IGNN after shared two-profile validation selection. Means and sample SD over five matched splits; bars are descriptive variability, not confidence intervals. The left panel compares each original-edge model with MLP; the right compares its original and degree-preserving rewired variants.}
\label{fig:modern}
\end{figure}
"""
    s=s.replace(r"\section{Discussion}",results+"\n"+r"\section{Discussion}")
    s=s.replace("The control is computationally simple to specify, although its workflow cost has not been benchmarked here.", "The control is computationally simple to specify, although its workflow cost has not been benchmarked here. The added models test more flexible behavior without turning the study into an architecture leaderboard. Their results are specific to compact configurations and the fixed label budget; the same-classifier diagnostic remains the cleanest contrast between a particular aggregation operator and raw attributes.")
    s=s.replace("The two alternative neural profiles examine only limited configuration/seed variation.", "The two alternative neural profiles and the shared extension search are deliberately narrow. The compact GPR-GNN, SGFormer and c-IGNN implementations were not calibrated against author-reported results, do not match parameter counts, and omit architecture-specific tuning; replication with official implementations, stronger alternatives and a larger tuning grid is important.")
    s=s.replace("more diverse heterophily-specialized baselines and serial resource profiling", r"more diverse heterophily-specialized baselines such as HMH \citep{hossen} and serial resource profiling")
    s=s.replace("For graph mining, the central contribution", "The extension of the protocol to adaptive filters and a global-attention architecture emphasizes that model selection and negative controls answer different questions. For graph mining, the central contribution")
    s=s.replace("The supplied selection script and CSVs reproduce Table~\\ref{tab:selection}.", "The supplied scripts and CSVs reproduce Tables~\\ref{tab:selection}, \\ref{tab:modern} and \\ref{tab:moderncontrast}.")
    references=r"""
\bibitem[Chien et~al.(2021)]{chien} Chien E, Peng J, Li P, Milenkovic O (2021) Adaptive universal generalized PageRank graph neural network. International Conference on Learning Representations. \url{https://arxiv.org/abs/2006.07988}
\bibitem[Gu et~al.(2025)]{gu} Gu M, Zheng Z, Zhou S, Liu M, Chen J, Tan Q, Li L, Bu J (2025) Making classic GNNs strong baselines across varying homophily: A smoothness--generalization perspective. Advances in Neural Information Processing Systems 38. \url{https://doi.org/10.52202/085713-1701}
\bibitem[Hossen and Sahoo(2026)]{hossen} Hossen MS, Sahoo A (2026) Hierarchical multi scale graph neural networks: Scalable heterophilous learning with oversmoothing and oversquashing mitigation. Proceedings of the 43rd International Conference on Machine Learning, PMLR 306:44038--44066. \url{https://proceedings.mlr.press/v306/hossen26a.html}
\bibitem[Wu et~al.(2023)]{sgformer} Wu Q, Zhao W, Yang C, Zhang H, Nie F, Jiang H, Bian Y, Yan J (2023) SGFormer: Simplifying and empowering transformers for large-graph representations. Advances in Neural Information Processing Systems 36. \url{https://doi.org/10.52202/075280-2826}
"""
    # Keep alphabetic order of the author-year bibliography.
    lines=s.splitlines()
    new_refs=[l for l in references.splitlines() if l.startswith(r"\bibitem")]
    for ref,anchor in zip(new_refs,["frasca","hamilton","kipf","yang"]):
        i=next(i for i,l in enumerate(lines) if r"{"+anchor+"}" in l and l.startswith(r"\bibitem"))
        lines.insert(i,ref)
    s="\n".join(lines)+"\n"
    a.out.write_text(s)
    print("Manuscript adapted; extension records:",len(records), "new selected classical:",new_classics)

if __name__=="__main__": main()
