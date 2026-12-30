"""Generate V7 paper insert and vector figure from audited summaries, not manual numbers."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scripts.make_v5_tables import tab,plt,F,M,pp
R=Path("results/v7_summary")
def pct(x):return pp(x,True)
def ci(row,k):return f"{pct(row[k])} [{pct(row[k+'_lo'])}, {pct(row[k+'_hi'])}]"
def main():
    counts=json.loads((R/"counts.json").read_text());d=pd.read_csv(R/"cases.csv");c=pd.read_csv(R/"conditions.csv")
    u=pd.read_csv(R/"units.csv");by=pd.read_csv(R/"by_model.csv");bs=pd.read_csv(R/"graph_bootstrap.csv")
    exp=u[u.grid=="expanded"].copy();res=u[u.grid=="restricted"].copy();ex=by[by.grid=="expanded"].copy()
    case=d[d.grid=="expanded"].copy();model_order=["MLP","GPR-GNN","SGFormer","c-IGNN"]
    ex=ex.set_index("model").reindex([m for m in model_order if m in ex.model.values]).reset_index()
    tab("v7_models","lrrrrrrr",["Learner","$n$","$5n$","$B$","$E_d$","$E_u$","Rev. $d/u$","All $d/u$"],
        [[r.model,int(r.n_units),int(r.n_case_seeds),pct(r.b),pct(r.e_degree),pct(r.e_uniform),f"{r.rev_degree_mean}/{r.rev_uniform_mean}",f"{r.rev_degree_all}/{r.rev_uniform_all}"] for r in ex.itertuples()])
    tab("v7_search","lrrrrrrr",["Learner","$\\Delta$ raw","$\\Delta$ obs.","$\\Delta B$","$\\Delta E_d$","$\\Delta E_u$","Agree $d$","Agree $u$"],
        [[r.model,pct(r.delta_raw),pct(r.delta_obs),pct(r.delta_b),pct(r.delta_e_degree),pct(r.delta_e_uniform),f"{100*r.grid_rev_agreement_degree:.1f}",f"{100*r.grid_rev_agreement_uniform:.1f}"] for r in ex.itertuples()])
    p=pd.read_csv(R/"v6_prefix_replay.csv")
    z=c[c.grid=="expanded"]
    new=int(z.expanded_new_profile.sum())
    msg=[]
    if counts["missing"]:msg.append("This extension is incomplete; "+str(len(counts["missing"]))+" planned graph--learner--seed cases are missing. Unit summaries exclude incomplete five-seed units. Do not interpret this as full protocol completion.")
    msg.append(f"The archive contains {counts['actual_case_seeds']}/{counts['planned_case_seeds']} planned unit-seed cases, {counts['candidate_fits']:,} candidate fits and {counts['conditions']} selected-condition records (each with both nested winners). All candidate validation scores and selected test metrics were recomputed from the recorded predictions. The expanded grid selected one of the added profiles in {new}/{len(z)} conditions; this is a validation result, not evidence of better generalization.")
    for kind,label in [("degree","degree-preserving"),("uniform","edge-count")]:
        s=int(case["rev_"+kind].sum());pr=int(case["rev5_"+kind].sum());m=int(exp["rev_"+kind+"_mean"].sum());all5=int(exp["rev_"+kind+"_all"].sum());prm=int(exp["rev5_"+kind+"_mean"].sum());prall=int(exp["rev5_"+kind+"_all"].sum())
        msg.append(f"With the {label} null, {s}/{len(case)} expanded-grid case-seeds show a strict reversal ({pr} exceed both five-point margins). Across {len(exp)} complete units the seed-mean contrasts reverse in {m}, including {prm} with both margins above five points; {all5} units show a strict reversal on every seed and {prall} exceed both five-point margins on every seed. The corresponding restricted-grid seed-mean reversal count is {int(res['rev_'+kind+'_mean'].sum())}/{len(res)}. These counts describe algorithmic sensitivity with fixed masks and nulls.")
    # Report individual identities and the strong negative result, without implying identical reversal units across grids.
    for kind in ("degree","uniform"):
        names=lambda q: ", ".join(f"{r.model} on {r.dataset}" for r in q[q["rev_"+kind+"_mean"]==1].itertuples()) or "none"
        msg.append(f"For the {kind} null, seed-mean reversal units are {names(res)} under the restricted grid and {names(exp)} under the expanded grid. Equal counts need not imply the same units. Across seeds, the lack of any expanded-grid all-seed strict reversal in this panel limits claims of initialization robustness.")
    # Exact count for directional agreement of estimates not independent observations.
    msg.append(f"Across complete expanded-grid units, the average within-unit seed standard deviations are {pp(exp.b_sd.mean())}, {pp(exp.e_degree_sd.mean())} and {pp(exp.e_uniform_sd.mean())} pp for $B$, $E_d$ and $E_u$. The paired indicators agree between restricted and expanded search in {int(case.grid_rev_agreement_degree.sum())}/{len(case)} degree-null and {int(case.grid_rev_agreement_uniform.sum())}/{len(case)} uniform-null case-seeds. The mean test-score changes by learner are shown in Table~\\ref{{tab:v7search}}; larger grids need not improve test estimates.")
    a=bs[bs.grid=="expanded"].set_index("metric")
    msg.append("Graph-balanced descriptive means and graph-cluster percentile intervals are $B="+pct(a.loc["b","mean"])+"$ ["+pct(a.loc["b","lo"])+", "+pct(a.loc["b","hi"])+"], $E_d="+pct(a.loc["e_degree","mean"])+"$ ["+pct(a.loc["e_degree","lo"])+", "+pct(a.loc["e_degree","hi"])+"], and $E_u="+pct(a.loc["e_uniform","mean"])+"$ ["+pct(a.loc["e_uniform","lo"])+", "+pct(a.loc["e_uniform","hi"])+"] pp. Resampling a five-graph panel is not external generalization evidence.")
    auth=case[case.model!="MLP"]
    msg.append(f"Relative to the same-mask, same-seed feature-only MLP, the expanded observed author-code learner underperforms in {int((auth.b_vs_mlp<0).sum())}/{int(auth.b_vs_mlp.notna().sum())} case-seeds; this separate contrast is not capacity-matched.")
    msg.append(f"For seed 42, the restricted grid was compared with {counts['prefix_conditions']} V6 condition records: {counts['prefix_exact_test_predictions']} have exactly identical selected test predictions and {counts['prefix_exact_val_predictions']} identical selected validation predictions. Maximum absolute test-score difference is {100*counts['prefix_max_abs_score_delta']:.6f} pp." if counts["prefix_conditions"] else "The legacy prefix comparison is pending.")
    replay=Path("docs/V7_REPLAY.log")
    if replay.exists():
        n=replay.read_text().count("fixture verified")
        msg.append(f"Two prespecified Texas fixtures were re-executed in separate processes with fresh output and separate c-IGNN caches. {n}/2 passed the comparison of non-resource records (numeric tolerance $10^{{-7}}$). This checks local repeatability; external reproduction remains necessary.")
    (M/"v7_narrative.tex").write_text("\n\n".join(msg)+"\n")
    abstract=f"A five-seed nested-grid follow-up covers {counts['actual_case_seeds']} matched neural cases; {int(exp.rev_degree_mean.sum())}/{len(exp)} complete graph--learner units show a degree-null reversal in seed-mean contrasts; {int(exp.rev_degree_all.sum())}/{len(exp)} reverse on every seed."
    if counts["missing"]:abstract+=" Coverage is partial."
    (M/"v7_numbers.tex").write_text(r"\newcommand{\VSevenAbstract}{"+abstract+"}\n")
    # Aligned fixed-unit contrasts with 95% seed-conditional intervals.
    order={m:i for i,m in enumerate(model_order)};exp["order"]=exp.model.map(order)
    exp=exp.sort_values(["order","dataset"],kind="stable").reset_index(drop=True)
    names=[r.dataset.replace("Chameleon-filtered","Chameleon-f.")+" / "+r.model for r in exp.itertuples()]
    colors={"MLP":"#2f6690","GPR-GNN":"#397e68","SGFormer":"#b34e2c","c-IGNN":"#785b99"}
    fig,axes=plt.subplots(1,3,figsize=(6.3,max(4.5,.26*len(exp)+1.1)),sharey=True)
    for ax,k,title in zip(axes,["b","e_degree","e_uniform"],["Net benefit $B$","Degree null $E_d$","Edge-count null $E_u$"]):
        for i,r in exp.iterrows():
            center=r[k]*100;lo=r[k+"_lo"]*100;hi=r[k+"_hi"]*100
            ax.errorbar(center,i,xerr=[[max(0,center-lo)],[max(0,hi-center)]],color=colors[r.model],fmt="o",markersize=4.2,capsize=2,lw=1.1)
        ax.axvline(0,color="#9aa0a6",lw=.8);ax.set_title(title,fontsize=10);ax.set_xlabel("Macro-F1 pp",fontsize=9);ax.tick_params(axis="x",labelsize=8);ax.grid(axis="x",alpha=.15)
    axes[0].set_yticks(range(len(names)),names,fontsize=9);axes[0].invert_yaxis()
    fig.subplots_adjust(left=.34,right=.99,bottom=.10,top=.93,wspace=.28)
    fig.savefig(F/"v7_intervals.pdf");plt.close(fig)
if __name__=="__main__":main()
