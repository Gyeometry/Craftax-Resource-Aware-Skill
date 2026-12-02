import argparse
import csv
import hashlib
import json
import time

import numpy as np
from controllers import P, PUBLIC, FULL, ROOTS, auto_controller, complete_controller, runtime as e, j

START = 471290000
SEEDS = range(138101, 138109)
OWNERS = ("ppo", "skill", "facility", "resources", "later_tool", "diamond", "other")


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def batch(seed, start, mode, original=None, modified=None):
    world = j.arange(start, start + e.B, dtype=j.int32)
    params, skill = e.load(seed), e.load_skill(seed + 15000)
    base = e.initial(*e.reset(world))
    source = original if mode == "A" else modified
    carry = original.initial(base) if mode == "A" else (
        *modified["initial"](base), j.zeros(e.B, j.int32), j.zeros((e.B, 3), j.int32), j.zeros(e.B, j.int32)
    )
    chunks = []
    keys = ("active action sampled_action reward done new_achievements skill_trigger skill_executed "
            "handoff skill_reason skill_goal_after skill_count ledger position post_position grid mob "
            "obs_tail pre_inventory post_inventory health post_health").split()
    while bool(carry[0][3].any()):
        assert len(chunks) < 625
        if mode == "A":
            carry, step = source.gated_chunk(params, skill, None, carry, world, *(j.int32(x) for x in ROOTS), "AUTO")
            step["controller"] = step["skill_executed"].astype(j.int32)
            for name in ("recovery_query", "recovery", "recovery_start", "recovery_cost"):
                step[name] = j.zeros_like(step["action"])
        else:
            carry, step = source["gated_chunk"](params, skill, None, carry, world, *(j.int32(x) for x in ROOTS), "AUTO", mode == "B")
            assert bool(j.all(~step["recovery"] | step["legal"]))
        chunks.append({k:np.asarray(step[k]) for k in keys + ["controller", "recovery_query", "recovery", "recovery_start", "recovery_cost"]})
    data = {k:np.concatenate([t[k] for t in chunks]) for k in chunks[0]}
    rows, traces = [], {}
    for lane in range(e.B):
        length = int(data["active"][:, lane].sum())
        d = {k:v[:length, lane] for k,v in data.items()}
        assert length and bool(d["done"][-1]) and int(d["skill_trigger"].sum()) <= 1 and int(d["skill_executed"].sum()) <= 16
        rewards = d["reward"]
        assert np.allclose(rewards,d["new_achievements"].sum(1)+0.1*(d["post_health"]-d["health"]),atol=1e-6)
        ach = d["new_achievements"].sum(0)
        owners = np.bincount(d["controller"], minlength=len(OWNERS))
        reasons = d["skill_reason"][d["handoff"]]
        damage = d["ledger"][-1]
        rows.append(row(seed,start+lane,mode,length,rewards,ach,owners,
                         int(d["skill_trigger"].sum()),int(d["skill_goal_after"].sum()),
                         reasons,int(d["post_health"][-1]),damage,
                         int(d["recovery_query"].sum()),int(d["recovery_start"].sum()),
                         int(np.sum((d["controller"]>0)&(d["action"]!=d["sampled_action"])))))
        if d["skill_trigger"].any():
            traces[start+lane] = d
    return rows,traces


def row(seed, world, mode, length, rewards, ach, owners, calls, completed, reasons,
        health, damage, queries, starts, deviations):
    assert len(owners)==len(OWNERS) and sum(owners)==length
    reasons=list(map(int,reasons))
    return dict(seed=seed,world=world,mode=mode,length=length,raw=float(np.sum(rewards,dtype=float)),
                calls=calls,completed=completed,terminal_health=health,death=int(health<=0),
                time_limit=int(length>=10000),end_codes="|".join(map(str,reasons)),
                recovery_queries=queries,recovery_starts=starts,interventions=int(sum(owners[1:])),
                changed_from_ppo=deviations,
                **dict(zip(OWNERS,map(int,owners))),**{f"ach{i}":int(v) for i,v in enumerate(ach)})


def batch_complete(source, seed, start):
    selected={w:0 for w in range(start,start+e.B)}
    rows,events=source["games"](seed,start,"C",selected)
    by_world={w:[] for w in selected}
    for event in events:
        if event["kind"]=="tick":
            by_world[event["world"]].append(event)
    output=[]
    for r in rows:
        d=by_world[r["world"]]
        owners=np.bincount([int(t["controller"]) for t in d],minlength=len(OWNERS))
        assert not owners[5] and len(d)==r["length"] and d[-1]["done"]
        assert abs(sum(t["reward"] for t in d)-r["raw"])<1e-6
        output.append(row(seed,r["world"],"C",r["length"],[r["raw"]],
                          [r[f"ach{i}"] for i in range(22)],owners,r["iron_calls"],r["completed"],
                          [t["reason"] for t in d if t["end"]],int(d[-1]["post_health"]),None,
                          int(sum(t["finish_query"] for t in d)),int(sum(t["route_start"] for t in d)),
                          sum(t["controller"]>0 and t["action"]!=t["pa"] for t in d)))
    return output


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("A","B","C","check"))
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    out=P/("smoke" if args.smoke else args.mode)
    out.mkdir(exist_ok=args.smoke)
    started=time.perf_counter()
    import gated_execution as original
    modified=auto_controller() if args.mode!="C" else None
    complete=complete_controller() if args.mode=="C" else None
    if args.mode=="check":
        a,x=batch(138101,471299968,"A",original,modified)
        b,y=batch(138101,471299968,"check",original,modified)
        for r,s in zip(a,b):
            assert all(r[k]==s[k] for k in r if k!="mode")
        for w,d in x.items():
            assert all(np.array_equal(d[k],y[w][k]) for k in d)
        (out/"auto_parity.json").write_text(json.dumps(dict(games=32,skill_histories=len(x)),indent=2))
        return
    for seed in ([138101] if args.smoke else SEEDS):
        for offset in ([0] if args.smoke else [0,32]):
            start=471299968 if args.smoke else START+offset
            rows,traces=(batch_complete(complete,seed,start),{}) if args.mode=="C" else batch(seed,start,args.mode,original,modified)
            write_csv(out/f"episodes_{args.mode}_{seed}_{offset}.csv",rows)
            if traces:
                np.savez_compressed(out/f"traces_{args.mode}_{seed}_{offset}.npz",**{f"{w}_{k}":v for w,d in traces.items() for k,v in d.items()})
            print(args.mode,seed,offset,"raw",round(float(np.mean([r["raw"] for r in rows])),4),flush=True)
    files=[P/"PROTOCOL.md",P/"controllers.py",P/"run.py",PUBLIC/"src/gated_execution.py",FULL/"study.py"]
    (out/f"manifest_{args.mode}.json").write_text(json.dumps(dict(seconds=time.perf_counter()-started,roots=ROOTS,source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2))


if __name__ == "__main__":
    main()
