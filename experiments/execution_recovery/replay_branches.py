"""Verify archived first-recovery branches against replayed physical and recurrent state."""
import hashlib
import json

import numpy as np
import pandas as pd
from controllers import P, ROOTS, auto_controller, runtime as e, j, jax


def main():
    branches=pd.read_csv(P/"branches.csv")
    branches=branches[branches.applied>0].copy()
    branches["offset"]=(branches.world-471290000)//32*32
    controller=auto_controller(capture=True)
    chunks=controller["gated_chunk"]
    result=[]
    for (seed,offset),group in branches.groupby(["seed","offset"]):
        world0=471290000+offset
        world=j.arange(world0,world0+e.B,dtype=j.int32)
        params,skill=e.load(seed),e.load_skill(seed+15000)
        initial=(*controller["initial"](e.initial(*e.reset(world))),j.zeros(e.B,j.int32),
                 j.zeros((e.B,3),j.int32),j.zeros(e.B,j.int32))
        a=b=initial
        with np.load(P/"A"/f"traces_A_{seed}_{offset}.npz") as old_a, np.load(P/"B"/f"traces_B_{seed}_{offset}.npz") as old_b:
            for start in range(0,int(group.tick.max())+1,16):
                a,ta=chunks(params,skill,None,a,world,*(j.int32(x) for x in ROOTS),"AUTO",False)
                b,tb=chunks(params,skill,None,b,world,*(j.int32(x) for x in ROOTS),"AUTO",True)
                for r in group[(group.tick>=start)&(group.tick<start+16)].itertuples():
                    lane=int(r.world-world0)
                    z=int(r.tick-start)
                    l1=jax.tree.leaves(ta["snapshot"])
                    l2=jax.tree.leaves(tb["snapshot"])
                    values=[np.asarray(v[z,lane]) for v in l1]
                    assert all(np.array_equal(x,np.asarray(y[z,lane])) for x,y in zip(values,l2,strict=True)), (seed,r.world,r.tick)
                    for payload,tr in ((old_a,ta),(old_b,tb)):
                        for key in ("action","reward","post_position","post_inventory"):
                            assert np.array_equal(payload[f"{r.world}_{key}"][r.tick],np.asarray(tr[key][z,lane]))
                    payload={f"leaf_{i}":v for i,v in enumerate(values)}
                    payload.update(world=r.world,tick=r.tick,roots=np.asarray(ROOTS),ppo_seed=seed,skill_seed=seed+15000)
                    target=P/"snapshots"/f"{seed}_{r.world}_{r.tick}.npz"
                    target.parent.mkdir(exist_ok=True)
                    np.savez_compressed(target,**payload)
                    result.append(dict(seed=int(seed),world=int(r.world),tick=int(r.tick),leaves=len(values),
                                       sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    (P/"state_replay_check.json").write_text(json.dumps(dict(checked=len(result),expected=len(branches),cases=result),indent=2))
    assert len(result)==len(branches)
    print("Exact state pairs:",len(result),flush=True)


if __name__=="__main__":
    main()
