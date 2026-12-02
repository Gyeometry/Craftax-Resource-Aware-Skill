"""Read-only adaptation of the archived public AUTO and complete controller."""
from pathlib import Path
import sys

P = Path(__file__).resolve().parent
REPRO = P.parent
PUBLIC = REPRO.parent
FULL = REPRO / "execution_recovery_engine"
ROOTS = (471291001, 471291002, 471291003)
sys.path[:0] = [str(PUBLIC / "src"), str(FULL)]

import jax
import jax.numpy as j
import runtime as runtime
from masks import extract
from public_route import plan_batch

runtime.B = 32


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one source anchor: {old}")
    return source.replace(old, new)


def auto_controller(capture=False):
    path = PUBLIC / "src/gated_execution.py"
    source = path.read_text(encoding="utf-8")
    source = source.replace("static_argnames=('mode',)", "static_argnames=('mode','recover_enabled')")
    source = replace_once(source, "sroot,mode):", "sroot,mode,recover_enabled):")
    source = replace_once(source, "c,sh,on,started,count,reason,first_candidate=cc;", "c,sh,on,started,count,reason,first_candidate,failed,last_moves,left=cc;")
    source = replace_once(source, "        nc,tr=e.transition", """        inv,ct,fn,_,front,known,front_mob,_,raw_grid,_=extract(ob)
        view=ob[:,:1323].reshape(B,7,9,21)
        grid=jnp.where(view[...,:17].sum(-1)>.5,raw_grid,0)
        face=ob[:,1339:1343].argmax(-1)+1
        mobs=view[...,17:21].any(-1)
        threats=view[...,jnp.array([17,19,20])].any(-1)
        risk=jax.lax.reduce_window(threats,False,jax.lax.bitwise_or,(1,3,3),(1,1,1),'SAME')
        invalid=known&(~jnp.isin(front,jnp.array([2,6,7,13]))|front_mob)
        signature=proposal*10+face
        blocked=((proposal==8)|(proposal==9))&invalid
        reverse=jnp.array([0,2,1,4,3])[jnp.clip(proposal,0,4)]
        cycle=(proposal>=1)&(proposal<=4)&(last_moves[:,0]==reverse)&(last_moves[:,1]==proposal)&(last_moves[:,2]==reverse)
        query=recover_enabled&execute&~first&~goal&~risk[:,3,4]&(jnp.rint(ob[:,1335]*10)>=2)
        query&=((blocked&(failed==signature))|cycle|(left>0))
        budget=jnp.where(left>0,jnp.minimum(16-count,left),16-count)
        cost,repair=jax.lax.cond(query.any(),lambda _:jax.pure_callback(plan_batch,
            tuple(jax.ShapeDtypeStruct((B,),jnp.int32) for _ in range(2)),
            query,grid,mobs,risk,inv,face,mask,budget,proposal,True),
            lambda _:(jnp.zeros(B,jnp.int32),jnp.zeros(B,jnp.int32)),None)
        recover=query&(cost>0)&(cost<=budget)&jnp.take_along_axis(mask,repair[:,None],1)[:,0]
        action=jnp.where(recover,repair,action)
        nc,tr=e.transition""")
    source = replace_once(source, "        end=(on&stop)|after", """        end=(on&stop)|after
        ni,nct,nfn,*_=extract(nc[0])
        moved=(tr['position']!=tr['post_position']).any(-1)
        made=(ni!=inv).any(-1)|(ct!=nct)|(fn!=nfn)
        failed=jnp.where(execute&blocked&~recover&~moved&~made,signature,0)
        last_moves=jnp.where((execute&~recover&moved&(action>=1)&(action<=4))[:,None],
            jnp.concatenate((last_moves[:,1:],action[:,None]),axis=1),0)
        new_recovery=recover&(left==0)
        left=jnp.where(recover&~end,cost-1,0)
        tr.update(recovery_query=query,recovery=recover,recovery_start=new_recovery,
                  recovery_cost=cost,legal=jnp.take_along_axis(mask,action[:,None],1)[:,0],
                  controller=jnp.where(recover,2,execute.astype(jnp.int32)),goal=goal,table=ct,furnace=fn)
""")
    source = replace_once(source, "count,rr,first_candidate),tr", "count,rr,first_candidate,failed,last_moves,left),tr")
    if capture:
        source = replace_once(source, "failed,last_moves,left=cc;ob=", "failed,last_moves,left=cc\n        snapshot=(c[1],c[2],sh,on,started,count,c[4],failed,last_moves,left)\n        ob=")
        source = replace_once(source, "        return (nc,", "        tr['snapshot']=snapshot\n        return (nc,")
    namespace = dict(__file__=str(path), plan_batch=plan_batch, extract=extract)
    exec(compile(source, str(path), "exec"), namespace)
    return namespace


def complete_controller():
    path = FULL / "study.py"
    source = path.read_text(encoding="utf-8")
    # Assign at the same priority as the existing action overrides.
    source = replace_once(source, "        nc,tr=e.transition", """        owner=j.where(supply_step,j.where(precall_move|precall_craft,2,3),0)
        owner=j.where(search,6,owner)
        owner=j.where(de,5,owner)
        owner=j.where(ie&~yield_to_policy,j.where(planned|route_exec|go_route|go_stone|repair_now|place_resample,2,1),owner)
        owner=j.where(guard|turn_iron,6,owner)
        owner=j.where(reverse_craft|second_craft|station_place|travel_step,4,owner)
        owner=j.where(ore_use|wood_bridge,3,owner)
        owner=j.where(public_route_step&~wood_bridge,j.where(route_dig,3,2),owner)
        owner=j.where(enemy_yield|followup_attack|tree_release|table_tree_release|furnace_ore_yield|station_stone_yield|move_yield|blocked_table_yield,0,owner)
        owner=j.where(support_override,6,owner)
        owner=j.where(tree_clear,3,owner)
        owner=j.where(reuse_step,2,owner)
        nc,tr=e.transition""")
    source = replace_once(source,"reuse_step,reuse_cost,mineral_yield],-1)","reuse_step,reuse_cost,mineral_yield,owner,tr['post_health']],-1)")
    source = replace_once(source,'["table_reuse_step","table_reuse_cost","mineral_yield"]','["table_reuse_step","table_reuse_cost","mineral_yield","controller","post_health"]')
    namespace = dict(__file__=str(path), __name__="archived_complete")
    exec(compile(source, str(path), "exec"), namespace)
    namespace["ROOTS"] = ROOTS
    base = namespace["CONFIG"]["public_station_wood_stack_prefilter"]
    namespace["CONFIG"]["C"] = (base[0], 0, *base[2:-1], 163)
    return namespace
