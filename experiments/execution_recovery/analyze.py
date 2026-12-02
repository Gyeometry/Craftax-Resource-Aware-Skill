from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import t

P = Path(__file__).resolve().parent

def main():
    tables=[pd.concat([pd.read_csv(f,dtype={"end_codes":"string"}) for f in sorted((P/m).glob("episodes*.csv"))]) for m in "ABC"]
    assert all(len(x)==512 and x[["seed","world"]].value_counts().eq(1).all() for x in tables)
    data=pd.concat(tables,ignore_index=True)
    data.to_csv(P/"episodes.csv",index=False)
    cols=["raw","length","death","calls","completed","interventions","changed_from_ppo","skill","facility","resources","later_tool","diamond","other","recovery_queries","recovery_starts",*[f"ach{i}" for i in range(22)]]
    assert (data[["ppo","skill","facility","resources","later_tool","diamond","other"]].sum(axis=1)==data.length).all()
    totals=data.groupby("mode")[cols].sum()
    totals["intervention_fraction"]=totals.interventions/totals.length
    totals["completion_per_call"]=totals.completed/totals.calls
    totals["completion_per_game"]=data.assign(success=data.completed>0).groupby("mode").success.mean()
    totals["raw_mean"]=totals.raw/512
    totals["length_mean"]=totals.length/512
    totals.to_csv(P/"totals.csv")
    seed=data.groupby(["mode","seed"])[cols].agg({"raw":"mean",**{c:"sum" for c in cols[1:]}})
    seed.to_csv(P/"by_model.csv")
    reasons=data.assign(end_codes=data.end_codes.fillna("").str.split("|")).explode("end_codes")
    reasons[reasons.end_codes.ne("")].groupby(["mode","end_codes"]).size().to_csv(P/"end_codes.csv")
    wide=data.pivot(index=["seed","world"],columns="mode",values=["raw","completed",*[f"ach{i}" for i in range(22)]])
    comparisons=[]
    effects=[]
    rng=np.random.default_rng(471291004)
    for better,base in ("BA","CB","CA"):
        d=wide.xs(better,axis=1,level="mode")-wide.xs(base,axis=1,level="mode")
        d.insert(0,"comparison",better+"-"+base)
        effects.append(d.reset_index())
        for metric in ("raw","completed","ach19","ach20","ach21"):
            v=d[metric].unstack().to_numpy()
            models=v.mean(1)
            error=t.ppf(.975,7)*models.std(ddof=1)/np.sqrt(8)
            i=rng.integers(0,8,(10000,8,1))
            w=rng.integers(0,64,(10000,1,64))
            blo,bhi=np.quantile(v[i,w].mean((1,2)),[.025,.975])
            comparisons.append(dict(comparison=better+"-"+base,metric=metric,mean=v.mean(),t_lo=v.mean()-error,t_hi=v.mean()+error,boot_lo=blo,boot_hi=bhi,wins=(v>1e-6).sum(),ties=(np.abs(v)<=1e-6).sum(),losses=(v< -1e-6).sum(),positive_models=(models>1e-6).sum(),negative_models=(models< -1e-6).sum()))
    pd.concat(effects).to_csv(P/"paired_effects.csv",index=False)
    pd.DataFrame(comparisons).to_csv(P/"statistics.csv",index=False)
    print(totals[["raw_mean","calls","completed","facility","interventions","ach19","ach20","ach21"]])
    print(pd.DataFrame(comparisons).to_string(index=False))


def analyze_branches():
    branches=[]
    ticks=[]
    for ap in sorted((P/"A").glob("traces*.npz")):
        _,_,seed,offset=ap.stem.split("_")
        with np.load(ap) as a, np.load(P/"B"/ap.name.replace("traces_A_", "traces_B_")) as b:
            for key in (k for k in a.files if k.endswith("_action") and not k.endswith("_sampled_action")):
                world=key.split("_")[0]
                prefix=world+"_"
                fetch=lambda archive,k: archive[prefix+k]
                interventions=np.flatnonzero(fetch(b,"recovery"))
                reason=fetch(a,"skill_reason")[fetch(a,"handoff")]
                if not len(interventions):
                    assert np.array_equal(fetch(a,"action"),fetch(b,"action"))
                    if 2 in reason:
                        branches.append(dict(seed=int(seed),world=int(world),tick=-1,applied=0,a_goal=0,b_goal=0,a_pick=int(fetch(a,"new_achievements")[:,20].sum()),b_pick=int(fetch(b,"new_achievements")[:,20].sum()),a_sword=int(fetch(a,"new_achievements")[:,21].sum()),b_sword=int(fetch(b,"new_achievements")[:,21].sum()),raw_delta=0,case="unrecovered_timeout"))
                    continue
                s=int(interventions[0])
                for field in ("action","reward","done","post_position","post_inventory","post_health"):
                    assert np.array_equal(fetch(a,field)[:s],fetch(b,field)[:s]), (world,field,s)
                for field in ("position","pre_inventory","health","grid","mob","obs_tail","sampled_action"):
                    assert np.array_equal(fetch(a,field)[s],fetch(b,field)[s]),(world,field,s)
                branches.append(dict(seed=int(seed),world=int(world),tick=s,applied=len(interventions),a_goal=int(fetch(a,"skill_goal_after").any()),b_goal=int(fetch(b,"skill_goal_after").any()),a_pick=int(fetch(a,"new_achievements")[:,20].sum()),b_pick=int(fetch(b,"new_achievements")[:,20].sum()),a_sword=int(fetch(a,"new_achievements")[:,21].sum()),b_sword=int(fetch(b,"new_achievements")[:,21].sum()),raw_delta=float(fetch(b,"reward").sum(dtype=float)-fetch(a,"reward").sum(dtype=float)),case="recovery"))
                for mode,z in [("A",a),("B",b)]:
                    for k in range(max(0,s-4),min(s+16,len(fetch(z,"action")))):
                        inv=fetch(z,"pre_inventory")[k,:4]
                        ticks.append(dict(seed=int(seed),world=int(world),mode=mode,tick=k,y=fetch(z,"position")[k,0],x=fetch(z,"position")[k,1],action=fetch(z,"action")[k],goal_after=int(fetch(z,"skill_goal_after")[k]),recovery=int(fetch(z,"recovery")[k]),wood=inv[0],stone=inv[1],coal=inv[2],iron=inv[3],grid=" ".join(map(str,fetch(z,"grid")[k].ravel()))))
    pd.DataFrame(branches).to_csv(P/"branches.csv",index=False)
    if ticks:
        pd.DataFrame(ticks).to_csv(P/"branch_ticks.csv",index=False)


if __name__=="__main__":
    import sys
    if "--branches-only" in sys.argv:
        analyze_branches()
    else:
        main()
        analyze_branches()
