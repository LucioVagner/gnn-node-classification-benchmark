"""Render manuscript V6 tables and figures from verified summaries."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from scripts.make_v5_tables import tab,pp,plt,F,M
from benchmark.mechanism_v6 import conditional,regular_binary_example
from benchmark.diagnostic_v4 import operator
from scipy.sparse import eye
R=Path("results/v6_summary")
def pct(x):return pp(x,True)
def bounds(a):
    lo,hi=int(a.min()),int(a.max())
    return f"{lo:,}" if lo==hi else f"{lo:,}--{hi:,}"
def main():
    t=pd.read_csv(R/"theory_graphs.csv")
    d=pd.read_csv(R/"official_cases.csv")
    g=pd.read_csv(R/"official_by_graph.csv")
    m=pd.read_csv(R/"official_by_model.csv")
    c=pd.read_csv(R/"coverage.csv")
    ct=json.loads((R/"counts.json").read_text())
    tab("v6_theory","lrrrrrrr",["Generator","Graphs","$B$","$E_d$","$E_u$","Rev. $d$","Rev. $u$","5 pp $d/u$"],[
       [label,len(q),pct(q.b.mean()),pct(q.e_degree.mean()),pct(q.e_uniform.mean()),q.rev_degree.sum(),q.rev_uniform.sum(),f"{q.rev5_degree.sum()}/{q.rev5_uniform.sum()}"] for k,label in (("plain","SBM"),("heterogeneous","Degree-het.")) for q in [t[t.kind==k]]])
    tab("v6_masks","lrrrrrrrr",["Dataset","Nodes","Edges","Feat.","Cls.","Masks","Train","Val.","Test"],[
        [k,f"{q.nodes.iloc[0]:,}",f"{q.edges.iloc[0]:,}",f"{q.features.iloc[0]:,}",q.classes.iloc[0],len(q),bounds(q.train),bounds(q.val),bounds(q.test)] for k,q in c.groupby("dataset")])
    tab("v6_official","lrrrrrrr",["Learner","$n$","Raw/id.","Obs.","$B$","$E_d$","$E_u$","Rev. $d/u$"],[
       [r.model,r.n,pp(r.raw),pp(r.obs),pct(r.b),pct(r.e_degree),pct(r.e_uniform),f"{r.rev_degree}/{r.rev_uniform} ({r.rev5_degree}/{r.rev5_uniform})"] for r in m.itertuples()])
    au=g[~g.model.isin(["LR","MLP"])]
    tab("v6_authors","llrrrrr",["Dataset","Author model","$n$","$B$","$E_d$","$E_u$","Rev. $d$"],[
       [r.dataset,r.model,r.n,pct(r.b),pct(r.e_degree),pct(r.e_uniform),r.rev_degree] for r in au.sort_values(["dataset","model"]).itertuples()])
    lr=d[d.model=="LR"]; ml=d[d.model=="MLP"]; a=d[~d.model.isin(["LR","MLP"])]
    msg=[]
    if ct["missing"]:
        msg.append("This review artifact is explicitly incomplete for "+", ".join("/".join(x) for x in ct["missing"])+". The following counts exclude those cases; no missing result is imputed.")
    msg.append(f"The archived block comprises {len(lr)} linear, {len(ml)} MLP and {len(a)} author-code model-mask cases ({ct['total_candidate_fits']:,} candidate fits). The same masks and labels are verified against source files, and selected predictions and validation ranking are recalculated. The linear study yields {lr.rev_degree.sum()}/{len(lr)} strict degree-null and {lr.rev_uniform.sum()}/{len(lr)} strict uniform-null reversals; {lr.rev5_degree.sum()} and {lr.rev5_uniform.sum()} respectively exceed both five-point margins.")
    msg.append("Comparing the first two controls with all twelve switches the positive edge-contrast indicator in "+str(sum((lr.e_degree_2>0)!=(lr.e_degree>0)))+" degree-null and "+str(sum((lr.e_uniform_2>0)!=(lr.e_uniform>0)))+" uniform-null cases. Across masks, mean realized null standard deviations are "+pp(lr.null_sd_degree.mean())+" and "+pp(lr.null_sd_uniform.mean())+" pp respectively. The null average is a finite-control statistic, not an exchangeable randomization test.")
    for model,q in [("LR",lr),("MLP",ml)]:
        loss=q[q.b<0]
        recovered=(loss.concat>loss.raw).sum()
        msg.append(f"For {model}, observed propagation underperforms raw features in {len(loss)}/{len(q)} masks; Concat exceeds raw in {recovered} of these. These are descriptive matched differences, not independent tests.")
    for r in g[(g.model=="LR") & g.dataset.isin(["Actor","Texas","Chameleon-filtered"])].itertuples():
        msg.append(f"For {r.dataset}, mean LR $B={pct(r.b)}$, $E_d={pct(r.e_degree)}$, and $E_u={pct(r.e_uniform)}$ pp across {r.n} masks.")
    msg.append(f"Across the author-code cases there are {a.rev_degree.sum()}/{len(a)} degree and {a.rev_uniform.sum()}/{len(a)} uniform strict sign reversals (five-point counts {a.rev5_degree.sum()} and {a.rev5_uniform.sum()}). Relative to matched feature-only MLP rather than the same-architecture identity ablation, the observed architecture is worse on {int((a.b_vs_mlp<0).sum())}/{int(a.b_vs_mlp.notna().sum())} cases. This cross-family contrast includes architecture and capacity differences. The results are deliberately kept separate from the scarce-label study and from the prototype accuracy calculations.")
    missing=c[c.train_classes<c.classes]
    if len(missing):
        msg.append(f"Fitting-class coverage is incomplete in {len(missing)} of the {len(c)} published masks; these cases occur on "+", ".join(sorted(missing.dataset.unique()))+". The full class set remains in scoring.")
    (M/"v6_official_narrative.tex").write_text("\n\n".join(msg)+"\n")
    abstract=f"The completed published-partition block covers {len(lr)} linear, {len(ml)} MLP and {len(a)} author-code cases, with {lr.rev_degree.sum()}, {ml.rev_degree.sum()} and {a.rev_degree.sum()} strict degree-null reversals respectively."
    (M/"v6_numbers.tex").write_text(r"\newcommand{\VExtensionAbstract}{"+abstract+"}\n")
    y,obs,ctrl=regular_binary_example()
    vals=[100*conditional(w,y,2)[0].mean() for w in [eye(len(y),format="csr"),operator(obs)@operator(obs),operator(ctrl)@operator(ctrl)]]
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw={"width_ratios":[1.15,1]})
    ne=np.linspace(1,24,200);threshold=.5+.5/np.sqrt(ne)
    ax[0].fill_between(ne,threshold,1,color="#d9eee4");ax[0].fill_between(ne,.5,threshold,color="#f6e0d8")
    ax[0].plot(ne,threshold,c="#315d75",lw=1.8)
    ax[0].text(11,.88,"Improves over raw",ha="center",color="#26644c")
    ax[0].text(7,.55,"Does not improve",ha="center",color="#934324")
    ax[0].set(xlim=(1,24),ylim=(.5,1.02),xlabel="Effective number of sources",ylabel="Weighted own-class mass",title="Conditional binary threshold")
    bars=ax[1].bar(["Raw","Observed","Same-degree\ncontrol"],vals,color=["#315d75","#57927a","#b45d40"],width=.65)
    ax[1].bar_label(bars,fmt="%.2f%%",padding=2,fontsize=8)
    ax[1].set(ylim=(0,105),ylabel="Expected accuracy (%)",title="Eight-node witness")
    fig.tight_layout();fig.savefig(F/"v6_mechanism.pdf");plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(7.3,3.1),sharex=True,sharey=True)
    markers={"LR":"o","MLP":"s","GPR-GNN":"^","SGFormer":"D","c-IGNN":"P"}
    for axis,null,title in zip(ax,["degree","uniform"],["Degree-preserving","Edge-count control"]):
        for model,q in d.groupby("model"):
            e=q["e_"+null];axis.scatter(100*q.b,100*e,marker=markers[model],s=27,c=np.where((q.b<0)&(e>0),"#bd5737","#315d75"),alpha=.84,label=model,edgecolors="white",linewidths=.3)
        axis.axhline(0,c="#8d969f",lw=.75);axis.axvline(0,c="#8d969f",lw=.75)
        axis.set(title=title,xlabel="Observed − raw/identity (pp)")
    ax[0].set_ylabel("Observed − mean null (pp)")
    handles,labels=ax[1].get_legend_handles_labels();fig.legend(handles,labels,loc="lower center",ncol=5,frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.12,1,1));fig.savefig(F/"v6_official.pdf");plt.close(fig)
    # Redraw the unchanged V5 interval estimates with reserved legend space.
    z=pd.read_csv(Path("results/v5_summary/cluster_bootstrap.csv")).set_index(["group","metric"])
    groups=["named","plain","heterogeneous"];labels=["Benchmark","SBM","Degree-heterog."]
    methods=[("gate75_delta","Gate vs. validation"),("null_increment","Add null to cal. validation"),("null_increment_smooth","Add null to cal. val. + smoothness")]
    fig,ax=plt.subplots(figsize=(6.9,3.3));colors=["#2F6690","#B34E2C","#3A7D67"]
    for i,k in enumerate(groups):
        for j,(method,label) in enumerate(methods):
            r=z.loc[(k,method)];mean=100*r["mean"]
            ax.errorbar(mean,i+(j-1)*.23,xerr=[[100*(r["mean"]-r.lo)],[100*(r.hi-r["mean"])]],fmt="o",capsize=3,color=colors[j],label=label if i==0 else None)
    ax.axvline(0,color="#777777",lw=.8);ax.set_yticks(range(3),labels);ax.invert_yaxis()
    ax.set_xlabel("Paired test macro-F1 difference (pp)",labelpad=6)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.015),ncol=1,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.23,right=.97,top=.96,bottom=.39)
    fig.savefig(F/"v6_policy_intervals.pdf");plt.close(fig)

if __name__=="__main__":main()
