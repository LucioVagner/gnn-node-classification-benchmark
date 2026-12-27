"""Generate all V5 LaTeX tables and vector figures from audited CSVs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R=Path("results/v5_summary");M=Path("manuscript/kais");F=M/"figures";F.mkdir(exist_ok=True)
P={"named":"Benchmark","plain":"SBM","heterogeneous":"Degree-heterog."}
COLORS={"blue":"#2F6690","orange":"#B34E2C","green":"#3A7D67","grey":"#52565B"}
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})


def tab(name,columns,headers,rows,small=True):
    f=M/(name+".tex")
    lines=[r"\small" if small else "",r"\begin{tabular}{"+columns+"}",r"\toprule"," & ".join(headers)+r" \\",r"\midrule"]
    lines += [" & ".join(str(v) for v in row)+r" \\" for row in rows]
    lines += [r"\bottomrule",r"\end{tabular}"]
    f.write_text("\n".join(lines)+"\n")


def pp(x,sign=False):return (f"{100*x:+.2f}" if sign else f"{100*x:.1f}") if pd.notna(x) else "--"
def nice(x):return x.replace("_","-")


def main():
    d=pd.read_csv(R/"cases.csv");g=pd.read_csv(R/"graphs.csv");s=pd.read_csv(R/"contrast_summary.csv");p=pd.read_csv(R/"policy_summary.csv",keep_default_na=False,na_values=[""]);b=pd.read_csv(R/"cluster_bootstrap.csv")
    n=g[g.kind=="named"]
    tab("v5_graphs","lrrrrrr",["Dataset","Nodes","Edges","Features","Classes","$h$","NSV"],
        [[r.graph,f"{r.nodes:,}",f"{r.edges:,}",f"{r.features:,}",r.classes,f"{r.homophily:.3f}",f"{r.nsv:.3f}"] for r in n.itertuples()])
    groups=["named","plain","heterogeneous"]
    v=s.set_index("group")
    tab("v5_contrasts","lrrrrrrr",["Panel","Cases","$B$","$E_d$","$L_d$","$E_u$","Rev. $d$","Rev. $u$"],
        [[P[k],int(v.loc[k,"n"]),pp(v.loc[k,"b"],True),pp(v.loc[k,"e"],True),pp(v.loc[k,"l"],True),pp(v.loc[k,"e_uniform"],True),int(v.loc[k,"reversal"]),int(v.loc[k,"uniform_reversal"])] for k in groups])
    nc=pd.read_csv(R/"named_contrasts.csv")
    def row_for(k):
        z=nc[nc.graph==k].set_index("train")
        return [k]+[pp(z.loc[t,c],True) for t in (5,20) for c in ("b","e","l")]
    tab("v5_named","lrrrrrr",["Dataset","$B_5$","$E_5$","$L_5$","$B_{20}$","$E_{20}$","$L_{20}$"],[row_for(k) for k in n.graph])
    labels=[("raw","Always raw"),("hop2","Always Hop2"),("val","Validation difference"),("null","Null difference"),("gate75","Binary Gate75"),("feature_nsv","Feature NSV $<0.5$"),("label_nsv","Observed label NSV $<0.5$"),
       ("cal_val","Cal: validation"),("cal_null","Cal: null"),("cal_dual","Cal: validation+null"),("cal_smooth","Cal: smoothness"),("cal_val_smooth","Cal: val.+smoothness"),("cal_all","Cal: val.+null+smoothness")]
    rows=[]
    for k,label in labels:
        z=p[p.policy==k].set_index("group")
        rows.append([label]+[pp(z.loc[t,c]) for t in groups for c in ("macro_f1","balanced_accuracy")])
    tab("v5_policies","lrrrrrr",["Policy","Bench. F1","BA","SBM F1","BA","Het. F1","BA"],rows)
    z=b.set_index(["group","metric"])
    def ci(k,m):
        r=z.loc[(k,m)];return f"{100*r['mean']:+.2f} [{100*r.lo:+.2f}, {100*r.hi:+.2f}]"
    tab("v5_bootstrap","lrrr",["Panel","Gate--validation","Dual--cal. val.","All--cal. val.+smooth."],
        [[P[k],ci(k,"gate75_delta"),ci(k,"null_increment"),ci(k,"null_increment_smooth")] for k in groups])
    # Exploratory practical threshold sensitivity, clearly separate from preregistered sign counts.
    threshold=[]
    for k in groups:
        q=d[d.kind==k]
        threshold.append(dict(group=k,n=len(q),strict=int(((q.b<0)&(q.e>0)).sum()),one_pp=int(((q.b<-.01)&(q.e>.01)).sum()),five_pp=int(((q.b<-.05)&(q.e>.05)).sum())))
    pd.DataFrame(threshold).to_csv(R/"practical_thresholds.csv",index=False)
    if (R/"mlp_summary.csv").exists():
        q=pd.read_csv(R/"mlp_summary.csv")
        tab("v5_mlp","lrrrrrrr",["Panel","Train","Cases","Raw","Hop2","Concat","$E_d$","Reversals"],
            [[P[r.kind],r.train,r.n,pp(r.raw),pp(r.hop2),pp(r.concat),pp(r.e,True),r.reversal] for r in q.itertuples()])
    if (R/"official_splits.csv").exists():
        o=pd.read_csv(R/"official_splits.csv");oo=o.groupby(["graph","model"])[["Raw","Hop2","Concat"]].mean()
        tab("v5_official","lrrrrrr",["Dataset","LR raw","Hop2","Concat","MLP raw","Hop2","Concat"],
            [[k]+[pp(oo.loc[(k,m),c]) for m in ("LR","MLP") for c in ("Raw","Hop2","Concat")] for k in sorted(o.graph.unique())])
    if (R/"upstream_summary.csv").exists():
        u=pd.read_csv(R/"upstream_summary.csv")
        ur=[]
        for (dataset,model),q in u.groupby(["dataset","model"]):
            q=q.set_index("condition")
            if not {"original","degree-null","identity"}<=set(q.index):continue
            orig=q.loc["original","mean"];null=q.loc["degree-null","mean"];identity=q.loc["identity","mean"]
            ur.append([dataset,model,int(q.loc["original","n"]),pp(identity),pp(orig),pp(null),pp(orig-identity,True),pp(orig-null,True)])
        tab("v5_upstream","llrrrrrr",["Dataset","Author model","$n$","Identity","Observed","Rewired","$B$","$E$"],ur)
    # Figure 1: explain paired differences structurally, not a decorative model.
    fig,ax=plt.subplots(figsize=(7,2.65));ax.set_xlim(0,10);ax.set_ylim(0,4);ax.axis("off")
    def box(x,y,w,h,label,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.08",linewidth=1,edgecolor=color,facecolor="#f6f8fa"))
        ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=9)
    for i,(label,c) in enumerate([("Raw features\n$X$",COLORS["grey"]),("Observed filter\n$P^2X$",COLORS["blue"]),("Randomized filter\n$P_j^2X$",COLORS["orange"])]):
        x=.25+i*3.25
        box(x,2.65,2.9,.85,label,c)
        ax.annotate("",xy=(x+1.45,2.25),xytext=(x+1.45,2.62),arrowprops=dict(arrowstyle="->",color="#60666a"))
        box(x,1.43,2.9,.75,"Matched fitting +\nvalidation selection",c)
        ax.annotate("",xy=(x+1.45,1.0),xytext=(x+1.45,1.40),arrowprops=dict(arrowstyle="->",color="#60666a"))
        ax.text(x+1.45,.79,["$F_0$","$F_o$","$\\overline{F_n}$"][i],ha="center",fontsize=12,color=c)
    ax.text(5,.15,"Net $B=F_o-F_0$     Edge contrast $E=F_o-\\overline{F_n}$     Null deficit $L=F_0-\\overline{F_n}$",ha="center",fontsize=9)
    ax.text(5,3.86,"Same graph/split, same learner family, same search budget",ha="center",weight="medium",fontsize=10)
    fig.tight_layout(pad=.2);fig.savefig(F/"v5_pipeline.pdf");plt.close(fig)
    # Figure 2: paired sign reversal regions.
    fig,axes=plt.subplots(1,3,figsize=(7.4,2.75),sharex=True,sharey=True)
    for ax,k in zip(axes,groups):
        q=d[d.kind==k];rev=(q.b<0)&(q.e>0)
        ax.axhspan(0,80,xmin=0,xmax=40/110,color="#f8e8e1",alpha=.85)
        ax.scatter(q.loc[~rev,"b"]*100,q.loc[~rev,"e"]*100,s=9,alpha=.52,c=COLORS["blue"],edgecolors="none")
        ax.scatter(q.loc[rev,"b"]*100,q.loc[rev,"e"]*100,s=11,alpha=.75,c=COLORS["orange"],edgecolors="none")
        ax.axhline(0,color="#777777",lw=.65);ax.axvline(0,color="#777777",lw=.65)
        ax.set_xlim(-40,70);ax.set_ylim(-15,75);ax.set_title(f"{P[k]}: {rev.sum()}/{len(q)}")
        ax.set_xlabel("Net benefit B (pp)")
    axes[0].set_ylabel("Observed vs degree-null E (pp)")
    fig.text(.5,.02,"Orange: positive edge contrast, negative net benefit",ha="center",fontsize=9,color=COLORS["orange"])
    fig.tight_layout(rect=(0,.075,1,1));fig.savefig(F/"v5_quadrants.pdf");plt.close(fig)
    # Figure 3: strong feature signal factorial, exact cell variability.
    fig,axes=plt.subplots(2,2,figsize=(7.1,4.8),sharex=True,sharey=True)
    for i,k in enumerate(("plain","heterogeneous")):
        for j,deg in enumerate((6,18)):
            ax=axes[i,j];q=d[(d.kind==k)&(d.train==20)&(d.signal==2)&(d.degree==deg)]
            stats=q.groupby("h")[["b","e"]].agg(["mean","std"])*100
            for key,color,marker,label in [("b",COLORS["blue"],"o","B: observed - raw"),("e",COLORS["orange"],"s","E: observed - null")]:
                ax.errorbar(stats.index,stats[(key,"mean")],yerr=stats[(key,"std")],label=label,color=color,marker=marker,capsize=2,lw=1.4)
            ax.axhline(0,color="#777777",lw=.7);ax.set_title(f"{P[k]}, target degree {deg}")
            ax.set_xticks([.1,1/3,.8],[".1","1/3",".8"])
            if j==0:ax.set_ylabel("Difference (F1 pp)")
    axes[0,0].legend(frameon=False,fontsize=7.4,loc="upper left")
    fig.supxlabel("Target within-class edge share");fig.tight_layout();fig.savefig(F/"v5_factorial.pdf");plt.close(fig)
    # Figure 4: incremental policy effect with clustered bootstrap intervals.
    fig,ax=plt.subplots(figsize=(6.9,3.1))
    methods=[("gate75_delta","Gate vs. validation"),("null_increment","Add null to cal. val."),("null_increment_smooth","Add null to cal. val.+smooth.")]
    colors=[COLORS["blue"],COLORS["orange"],COLORS["green"]]
    for i,k in enumerate(groups):
        for j,(m,label) in enumerate(methods):
            r=z.loc[(k,m)];y=i+(j-1)*.23;mean=100*r["mean"]
            ax.errorbar(mean,y,xerr=[[100*(r["mean"]-r.lo)],[100*(r.hi-r["mean"])]],fmt="o",capsize=2,color=colors[j],label=label if i==0 else None)
    ax.axvline(0,color="#777777",lw=.8);ax.set_yticks(range(3),[P[k] for k in groups]);ax.invert_yaxis()
    ax.set_xlabel("Paired test macro-F1 difference (pp)");ax.legend(loc="lower center",bbox_to_anchor=(.5,-.48),frameon=False,ncol=1,fontsize=8)
    fig.tight_layout(rect=(0,.15,1,1));fig.savefig(F/"v5_policy_intervals.pdf",bbox_inches="tight");plt.close(fig)
if __name__=="__main__":main()
