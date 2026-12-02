"""Frozen Craftax multi-call and diamond intervention. Only public observations enter controllers."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
from public_route import plan_batch
from wood_bridge import reserve_batch
from table_reuse import reuse_batch
from excavation_route import plan_excavation_batch
from route_support import batch as route_support_batch
from functools import partial
OUT=Path(__file__).resolve().parent
SRC=OUT.parents[1]/"src"
sys.path.insert(0,str(SRC))
import runtime as e
from skill import NET,facts
from auto_gate import auto_gate
from station_route import batch as precall_batch
from masks import extract
ROOTS=(717101,717102,717103)
B=32
e.B=B
MODES={"baseline":(1,0,False),"retry":(3,0,False),"visible":(1,1,False),
       "retry_visible":(3,1,False),"prospect":(1,2,False),"retry_prospect":(3,2,False),
       "shared_one":(1,1,True)}
OFF=[(0,-1),(0,1),(-1,0),(1,0)]

WOOD=j.array([0,0,0,0,0,0,0,0,2,0,0,1,1,1,1,1,1])
STONE=j.array([0,0,0,0,0,0,0,1,0,1,0,0,1,1,0,1,1])

def neighbors(a):
    pad=j.pad(a,((0,0),(1,1),(1,1)),constant_values=999)
    return j.stack([pad[:,1+y:8+y,1+x:10+x] for y,x in OFF],-1)

def guidance(grid,mobs,inv,face,arrows,project,keep_goal=0,remaining=16):
    # Finite relaxation on local map. The centre is the current player.
    walk=j.isin(grid,j.array([2,6,7,13]))
    dig=(grid==5)|(((grid==4)|(grid==8))&(inv[:,6,None,None]>0))|((grid==9)&(inv[:,7,None,None]>0))
    target=(grid==10)&~mobs
    cost=j.where(mobs,999,j.where(walk,1,j.where(dig,3,999)))
    dist=j.where(target,0,999)
    def relax(_,dist):
        return j.minimum(dist,(neighbors(dist+j.where(target,1,cost))).min(-1))
    dist=jax.lax.fori_loop(0,16,relax,dist)
    vals=neighbors(dist+j.where(target,1,cost))[:,3,4]
    row,col=j.mgrid[-3:4,-4:5]
    points=j.stack((row,col),-1).reshape(63,2)
    off=j.array(OFF)
    adjacent=neighbors(grid)[:,3,4]
    mining=(face[:,None]==j.arange(1,5))&j.isin(adjacent,j.array([4,5,8,9,10]))
    arrival=j.where(mining[...,None],0,off)
    delta=points[None,None,:,:]-arrival[:,:,None,:]
    near_ray=((delta[...,0]==0)|(delta[...,1]==0))&(j.abs(delta).sum(-1)<=2)
    blocked=(arrows.reshape(B,1,63)&near_ray).any(-1)
    original=vals.argmin(-1)
    original_cost=vals.min(-1)
    vals=j.where(blocked&project,999,vals)
    restricted=project&(original_cost<=16)&j.take_along_axis(blocked,original[:,None],axis=1)[:,0]
    # Recenter the public crop only for actual traversable first tiles.
    traversable=j.isin(adjacent,j.array([2,6,7,13])) & ~neighbors(mobs.astype(j.int32))[:,3,4].astype(bool)
    first_position=j.where(traversable[...,None],off,0)
    offset=points[None,None,:,:]-first_position[:,:,None,:]
    still_visible=(j.abs(offset[...,0])<=3)&(j.abs(offset[...,1])<=4)
    retained=(still_visible&target.reshape(B,1,63)).any(2)
    safe_values=j.where(retained,vals,999)
    has_retaining_route=safe_values.min(-1)<=16
    default_choice=vals.argmin(-1)
    default_retains=j.take_along_axis(retained,default_choice[:,None],1)[:,0]
    simple=(keep_goal==1)&~default_retains&has_retaining_route
    def complete_visible_route(_):
        targets=target.reshape(B,63)
        costs=j.full((B,4),999,j.int32)
        def by_target(index, best):
            occurs=targets[:,index]
            def restricted_route(_):
                ty=points[index,0]
                tx=points[index,1]
                inside=(j.abs(row-ty)<=3)&(j.abs(col-tx)<=4)
                initial=j.full((B,7,9),999,j.int32).at[:,ty+3,tx+4].set(0)
                arrival_cost=j.where(inside,cost,999).at[:,ty+3,tx+4].set(1)
                def relaxation(_, distance):
                    return j.where(inside,j.minimum(distance,neighbors(distance+arrival_cost).min(-1)),999)
                restricted=jax.lax.fori_loop(0,16,relaxation,initial)
                first_cost=neighbors(restricted+arrival_cost)[:,3,4]
                first_cost=j.where(occurs[:,None]&~(blocked&project),first_cost,999)
                return j.minimum(best,first_cost)
            return jax.lax.cond(occurs.any(),restricted_route,lambda _:best,None)
        return jax.lax.fori_loop(0,63,by_target,costs)
    complete_cost=jax.lax.cond(keep_goal==2,complete_visible_route,
                                lambda _:j.full_like(vals,999),None)
    use_complete=(keep_goal==2)&(complete_cost.min(1)<=j.broadcast_to(remaining,(B,)))
    sight_changed=simple|(use_complete&(complete_cost.argmin(1)!=default_choice))
    vals=j.where(use_complete[:,None],complete_cost,j.where(simple[:,None],safe_values,vals))
    direction=vals.argmin(-1)+1
    valid=vals.min(-1)<=16
    adj=neighbors(grid)[:,3,4]
    tile=j.take_along_axis(adj,(direction-1)[:,None],axis=1)[:,0]
    action=j.where((face==direction)&j.isin(tile,j.array([4,5,8,9,10])),5,direction)
    return valid,action,restricted,sight_changed,vals.min(-1)


DELTAS=j.array([(0,0),*OFF],j.int32)

def pair_layout(grid,occupied,face,mask,standing_only=False,side_only=None):
    # Plan a placement, a perpendicular sidestep, and a second placement.
    walk=j.isin(grid,j.array([2,6,7,13]))&~occupied
    offsets=DELTAS[None,:,None,:]
    d=j.where(j.arange(5)[None,:]>0,j.arange(5)[None,:],face[:,None])
    axial=DELTAS[d][:,:,None,:]
    side=DELTAS[None,None,1:,:]
    def clear(offset):
        y,x=offset[...,0]+3,offset[...,1]+4
        inside=(y>=0)&(y<7)&(x>=0)&(x<9)
        idx=(j.clip(y,0,6)*9+j.clip(x,0,8)).reshape(offset.shape[0],-1)
        cells=j.take_along_axis(walk.reshape(B,63),j.broadcast_to(idx,(B,idx.shape[1])),axis=1)
        return cells.reshape((B,*offset.shape[1:-1]))&inside
    v=clear(offsets)&clear(offsets+axial)&clear(offsets+side)&clear(offsets+2*side)
    v&=(axial*side).sum(-1)==0
    v&=j.concatenate([mask[:,8:9],mask[:,1:5]],axis=1)[:,:,None]
    if standing_only:
        v&=j.arange(5)[None,:,None]==0
    if side_only is not None:
        v&=j.arange(1,5)[None,None,:]==side_only[:,None,None]
    return v



def projectile_paths(arrow,face):
    starts=DELTAS[None,:,None,:]
    direction=j.where(j.arange(5)[None,:]>0,j.arange(5)[None,:],face[:,None])
    axes=DELTAS[direction][:,:,None,:]
    side=DELTAS[None,None,1:,:]
    area=j.stack(j.meshgrid(j.arange(7)-3,j.arange(9)-4,indexing="ij"),-1).reshape(63,2)
    arrows=arrow.reshape(B,1,1,63)
    def threat(tile,reach):
        delta=area[None,None,None,:,:]-tile[:,:,:,None,:]
        distance=j.abs(delta).sum(-1)
        aligned=(delta[...,0]==0)|(delta[...,1]==0)
        return (arrows&aligned&(distance<=reach)).any(-1)
    length=j.array([3,4,4,4,4])[None,:,None,None]
    return threat(starts+axes,length)|threat(starts+2*side,length)



def skeleton_fireline(skeletons, stance, aim):
    y,x=j.mgrid[-3:4,-4:5]
    cells=j.stack((y,x),-1).reshape(63,2)
    delta=cells-stance[...,None,:]
    distance=(delta*aim[...,None,:]).sum(-1)
    aligned=(delta==distance[...,None]*aim[...,None,:]).all(-1)
    shapes=(B,)+(1,)*(aligned.ndim-2)+(63,)
    return (skeletons.reshape(shapes)&aligned&(distance>=2)&(distance<=5)).any(-1)


def short_fireline(skeletons,face):
    offsets=DELTAS[None,:,None,:]
    direction=j.where(j.arange(5)[None,:]>0,j.arange(5)[None,:],face[:,None])
    axis=DELTAS[direction][:,:,None,:]
    sides=DELTAS[None,None,1:,:]
    return skeleton_fireline(skeletons,offsets,axis)|skeleton_fireline(skeletons,offsets+sides,sides)

def long_approach(grid, occupied, mask, remaining, arrows, protect, skeletons, anticipate):
    # Check each entry, the table, the side step, and the furnace in the current public grid.
    from itertools import product
    candidates = [(a, b, 0, c) for a,b,c in product(range(1,5), repeat=3)]
    candidates += list(product(range(1,5), repeat=4))
    first, second, third, side = j.array(candidates).T
    p1, p2 = DELTAS[first], DELTAS[first]+DELTAS[second]
    p3 = p2+DELTAS[third]
    axial = DELTAS[j.where(third==0,second,third)]
    sideways = DELTAS[side]
    walk = j.isin(grid,j.array([2,6,7,13])) & ~occupied

    def clear(p):
        y,x = p[:,0]+3,p[:,1]+4
        valid = (y>=0)&(y<7)&(x>=0)&(x<9)
        return walk[:,j.clip(y,0,6),j.clip(x,0,8)] & valid

    valid = clear(p1)&clear(p2)&clear(p3)&clear(p3+axial)
    valid &= clear(p3+sideways)&clear(p3+2*sideways)
    valid &= ((axial*sideways).sum(-1)==0)&mask[:,first]
    valid &= remaining[:,None] >= j.where(third==0,5,6)
    def hazard(site, time):
        y,x=j.mgrid[-3:4,-4:5]
        cells=j.stack((y,x),-1).reshape(63,2)
        delta=cells[None,:,:]-site[:,None,:]
        aligned=(delta[...,0]==0)|(delta[...,1]==0)
        within=j.abs(delta).sum(-1)<=time[:,None]
        return (arrows.reshape(B,1,63)&aligned&within).any(2)

    drive=j.where(third==0,2,3)
    risky=hazard(p3+axial,drive+1)|hazard(p3+2*sideways,drive+3)
    # Candidate axis is bound to the proposal dimension, not the batch dimension.
    fired=skeleton_fireline(skeletons,p3[None,:,:],axial[None,:,:])
    fired|=skeleton_fireline(skeletons,(p3+sideways)[None,:,:],sideways[None,:,:])
    allowed=valid&~(risky&protect)&~(fired&anticipate)
    return allowed.any(1), first[allowed.argmax(1)]



def reachable_stance_danger(enemy):
    # One-step cardinal enemy movement followed by the original 3x3 danger check.
    padded=j.pad(enemy,((0,0),(1,1),(1,1)),constant_values=False)
    reachable=enemy|padded[:,0:7,1:10]|padded[:,2:9,1:10]|padded[:,1:8,0:9]|padded[:,1:8,2:11]
    near=jax.lax.reduce_window(reachable,False,jax.lax.bitwise_or,(1,3,3),(1,1,1),"SAME")
    start=DELTAS[None,:,None,:]
    side=DELTAS[None,None,1:,:]
    def at(offset):
        idx=(offset[...,0]+3)*9+offset[...,1]+4
        flat=j.take(near.reshape(B,-1),idx.reshape(-1),axis=1)
        return flat.reshape((B,*offset.shape[1:-1]))
    return at(start)|at(start+side)

def one_station_pose(grid, occupied, inv, face, mask, risk):
    walk=j.isin(grid,j.array([2,6,7,13]))&~occupied&~risk
    def near(tile):
        return jax.lax.reduce_window(grid==tile,False,jax.lax.bitwise_or,(1,3,3),(1,1,1),"SAME")
    had_table=near(11);had_furnace=near(12)
    for_table=had_furnace&~had_table&(inv[:,0,None,None]>=3)
    for_furnace=had_table&~had_furnace&(inv[:,1,None,None]>=2)
    goals=(for_table|for_furnace)&walk
    neighbors_open=neighbors(walk.astype(j.int32))==1
    terminal=goals[...,None]&neighbors_open
    d=j.where(terminal,0,99)
    def forward_cost(cost):
        return j.stack([neighbors(cost[...,k])[...,k] for k in range(4)],axis=-1)
    def relax(_,cost):
        step=j.where(neighbors_open,forward_cost(cost)+1,99).min(-1)
        return j.where(walk[...,None],j.minimum(cost,step[...,None]),99)
    d=jax.lax.fori_loop(0,4,relax,d)
    legal_movement=neighbors_open[:,3,4]&mask[:,1:5]
    available=j.where(legal_movement,forward_cost(d)[:,3,4]+2,99)
    direct_action=j.where(for_table[:,3,4],8,9)
    front_ok=j.take_along_axis(terminal[:,3,4],(face-1)[:,None],axis=1)[:,0]
    direct=front_ok&j.take_along_axis(mask,direct_action[:,None],axis=1)[:,0]
    return j.where(direct,1,available.min(1)),j.where(direct,direct_action,available.argmin(1)+1)

def recovery(grid,occupied,front,front_mob,face,inv,table,furnace):
    walk=j.isin(grid,j.array([2,6,7,13]))&~occupied
    def near(tile):
        return jax.lax.reduce_window(grid==tile,False,jax.lax.bitwise_or,(1,3,3),(1,1,1),'SAME')
    co=walk&near(11)&near(12)
    dist=j.where(co,0,99)
    def advance(_,d):
        adj=neighbors(d).min(-1)
        return j.where(walk,j.minimum(d,adj+1),99)
    dist=jax.lax.fori_loop(0,15,advance,dist)
    steps=neighbors(dist)[:,3,4]
    route=steps.min(1)<99
    valid_front=j.isin(front,j.array([2,6,7,13]))&~front_mob
    build_table=furnace&~table&valid_front&(inv[:,0]>=3)
    build_furnace=table&~furnace&valid_front&(inv[:,1]>=2)
    action=j.where(route,steps.argmin(1)+1,j.where(build_table,8,j.where(build_furnace,9,0)))
    return action,route,build_table|build_furnace,steps.min(1)+1

SUPPLY_LIMIT = 3
learned_need = json.loads((SRC / "learned_resource_model.json").read_text(encoding="utf-8"))
BASE_MATERIALS = j.array(learned_need["resource_lower"])
TABLE_RESERVE = j.array(next(x["cost"] for x in learned_need["predicates"] if x["predicate"] == "table"))
FURNACE_RESERVE = j.array(next(x["cost"] for x in learned_need["predicates"] if x["predicate"] == "furnace"))
ENDPOINTS = ((3,4),(3,3),(3,5),(2,4),(4,4))
OFFSETS_8 = tuple((dy,dx) for dy in (-1,0,1) for dx in (-1,0,1) if (dy,dx)!=(0,0))

def ready_endpoint(grid, mobs, inv, face, mask, target_tile, budget):
    front_tiles=j.stack([j.stack([grid[:,y+dy,x+dx] for dy,dx in OFF],-1) for y,x in ENDPOINTS],1)
    front_mobs=j.stack([j.stack([mobs[:,y+dy,x+dx] for dy,dx in OFF],-1) for y,x in ENDPOINTS],1)
    ore=(front_tiles==target_tile[:,None,None])&~front_mobs
    follows=j.concatenate([face[:,None],j.broadcast_to(j.arange(1,5),(B,4))],1)
    is_facing=j.take_along_axis(ore,(follows-1)[...,None],axis=2)[...,0]
    steps=(j.arange(5)>0)[None]+1+(~is_facing).astype(j.int32)
    dirs=ore.argmax(-1)+1
    toward=j.concatenate([j.where(is_facing[:,0],5,dirs[:,0])[:,None],j.broadcast_to(j.arange(1,5),(B,4))],1)
    spot_grid=j.stack([grid[:,y,x] for y,x in ENDPOINTS],1)
    spot_mobs=j.stack([mobs[:,y,x] for y,x in ENDPOINTS],1)
    allowed_spots=j.concatenate([j.ones((B,1),bool),mask[:,1:5]],axis=1)
    surrounding=j.stack([j.stack([grid[:,y+dy,x+dx] for dy,dx in OFFSETS_8],-1) for y,x in ENDPOINTS],1)
    nearby_table=(surrounding==11).any(-1)
    nearby_furnace=(surrounding==12).any(-1)
    need=BASE_MATERIALS+(~nearby_table[...,None])*TABLE_RESERVE+(~nearby_furnace[...,None])*FURNACE_RESERVE
    forecast=inv[:,:4]+jax.nn.one_hot(j.where(target_tile==5,0,j.where(target_tile==4,1,2)),4)
    auto=(forecast[:,None,:]>=need).all(-1)&(surrounding>0).all(-1)
    can=allowed_spots&~spot_mobs&j.isin(spot_grid,j.array([2,6,7,13]))&ore.any(-1)&auto&(steps<=budget[:,None])
    current_allowed=j.take_along_axis(mask,toward[:,0,None],axis=1)[:,0]
    can=can.at[:,0].set(can[:,0]&current_allowed)
    selected=j.where(can,steps,99).argmin(1)
    result=j.take_along_axis(toward,selected[:,None],axis=1)[:,0]
    duration=j.take_along_axis(steps,selected[:,None],axis=1)[:,0]
    return can.any(1),result,duration


def supply_action(grid, mobs, inv, face, mask, front, front_mob, front_known, iron_only=False):
    missing_wood=(inv[:,0]==0)&(inv[:,1:4]>=1).all(1)
    missing_coal=(inv[:,2]==0)&(inv[:,j.array([0,1,3])]>=1).all(1)&(inv[:,6]>0)
    target_tile=j.where(missing_wood,5,8)
    suitable=missing_wood|missing_coal
    need_ore=(inv[:,3]==0)&(inv[:,:3]>=1).all(1)&(inv[:,7]>0)
    suitable=j.where(iron_only,need_ore,suitable)
    target_tile=j.where(iron_only,9,target_tile)
    walk=j.isin(grid,j.array([2,6,7,13]))&~mobs
    target=(grid==target_tile[:,None,None])&~mobs
    goals=walk&(neighbors(target.astype(j.int32))==1).any(-1)
    costs=j.where(goals,0,99)
    def relax(_, d):
        return j.where(walk,j.minimum(d,neighbors(d).min(-1)+1),99)
    costs=jax.lax.fori_loop(0,2,relax,costs)
    here=costs[:,3,4]
    around_cost=neighbors(costs)[:,3,4]
    around_walk=(neighbors(walk.astype(j.int32))[:,3,4]==1)&mask[:,1:5]
    adjacent=(neighbors(target.astype(j.int32))[:,3,4]==1)&mask[:,1:5]
    can_turn=adjacent.any(1)
    front_ok=(front==target_tile)&front_known&~front_mob&mask[:,5]
    shift_legal=around_walk&(around_cost<here[:,None])
    move=j.where(shift_legal,around_cost,999).argmin(1)+1
    turn=adjacent.argmax(1)+1
    action=j.where(front_ok,5,j.where(can_turn,turn,move))
    remaining=j.where(front_ok,1,j.where(can_turn,2,j.where(shift_legal.any(1),here+2,99)))
    return suitable, front_ok, action, remaining, target_tile

def resource_facing_route(grid, blocked, face, mask, target_tile, policy_action, preserve_ties):
    """Minimum public movement, turning and gathering among the five stances."""
    walk=j.isin(grid,j.array([2,6,7,13]))&~blocked
    target=(grid==target_tile[:,None,None])&~blocked
    sides=neighbors(target.astype(j.int32))==1
    gates=j.stack([sides[:,y,x] for y,x in ENDPOINTS],axis=1)
    access=j.stack([walk[:,y,x] for y,x in ENDPOINTS],axis=1)
    movement=j.broadcast_to(j.arange(1,5),(B,4))
    facing=j.concatenate([face[:,None],movement],axis=1)
    looks_at_target=j.take_along_axis(gates,(facing-1)[...,None],axis=2)[...,0]
    possible_turns=gates[:,0]&mask[:,1:5]
    own_turn=j.clip(policy_action-1,0,3)
    prefer_turn=preserve_ties&(policy_action>=1)&(policy_action<=4)
    prefer_turn&=j.take_along_axis(possible_turns,own_turn[:,None],axis=1)[:,0]
    turn=j.where(prefer_turn,policy_action,possible_turns.argmax(1)+1)
    directly=looks_at_target[:,0]&mask[:,5]
    first=j.concatenate([j.where(directly,5,turn)[:,None],movement],axis=1)
    enabled=j.concatenate([(directly|possible_turns.any(1))[:,None],mask[:,1:5]],axis=1)
    steps=1+(j.arange(5)>0)[None]+(~looks_at_target).astype(j.int32)
    steps=steps.at[:,0].set(j.where(directly,1,2))
    usable=access&enabled&gates.any(2)
    cost=j.where(usable,steps,99)
    score=2*cost+(preserve_ties&(first!=policy_action[:,None]))
    choice=score.argmin(1)[:,None]
    best=j.take_along_axis(cost,choice,axis=1)[:,0]
    action=j.take_along_axis(first,choice,axis=1)[:,0]
    own=j.where(usable&(first==policy_action[:,None]),steps,99).min(1)
    return best<99,action,best,own


def accepts_resource_route(mode, facing_target):
    return facing_target | (mode >= 2)


@jax.jit
def block(par,sk,world,carr,iron_limit,dmode,delay,event_gate,risk_gate,diamond_wait,repair,explore,supply_enabled=0,exact_health=0,path_conflict=0,resample_placement=0,first_guide_action=0,keep_sight=0,post_diamond_tools=0,second_ore=0,water_route_limit=0,align_ablation=0):
    no_second_pick=align_ablation==176
    mineral_ppo_yield=align_ablation==175
    precall_finish=align_ablation==104
    zero_reserve=(align_ablation==137)|(align_ablation==138)
    reserve_ppo_ties=align_ablation==138
    clear_furnace_tree=align_ablation==109
    retain_wood_target=(align_ablation==163)|mineral_ppo_yield|no_second_pick
    reuse_existing_table=(align_ablation==162)|retain_wood_target
    avoid_impossible_furnace=(align_ablation==108)|reuse_existing_table|clear_furnace_tree|(align_ablation==111)|zero_reserve
    resume_progress=align_ablation==111
    precall_checked=(align_ablation==105)|avoid_impossible_furnace
    precall_walk=(align_ablation==103)|precall_finish|precall_checked
    align_ablation=j.where(precall_walk,87,align_ablation)
    shortest_public=(align_ablation==85)|(align_ablation==87)
    protect_support=align_ablation==86
    stone_before_station=(align_ablation==83)|(align_ablation==87)
    furnace_ore_recovery=align_ablation==82
    table_tree_recovery=(align_ablation==78)|(align_ablation==80)
    cycle_route_recovery=(align_ablation==79)|(align_ablation==80)
    align_ablation=j.where(table_tree_recovery|cycle_route_recovery|furnace_ore_recovery|stone_before_station|shortest_public|protect_support,76,align_ablation)
    base_prefilter=align_ablation==77
    use_wood_prefilter=(align_ablation==76)|base_prefilter
    yield_move_to_mining=(align_ablation==67)|(align_ablation==76)
    yield_move_to_attack=align_ablation==68
    repeat_no_danger=(align_ablation==65)|yield_move_to_mining|yield_move_to_attack
    repeat_danger=align_ablation==66
    unconditioned_tree_action=(align_ablation==64)|repeat_no_danger|repeat_danger
    preserve_tree_action=(align_ablation==62)|(align_ablation==63)|unconditioned_tree_action
    align_ablation=j.where(unconditioned_tree_action|base_prefilter,19,j.where(align_ablation==63,61,j.where(align_ablation==62,33,align_ablation)))
    def step(carr,_):
        c,sh,on,iron_calls,count,next_iron,dused,don,dcount,heading,previous_facts,seen_last,last_fail,expl_used,expl_dir,stall,pair_phase,pair_side,pair_used,excavation_used,pending_stock,site_attempt,site_pending,rock_stage,rock_direction,supply_used,supply_left,supply_spent,guidance_resumed,iron_observed,turn_used,second_used,travel_used,travel_on,travel_count,craft_window,late_placed,diamond_known,last_three,loop_used,cycle_route_left,failed_place_code,ore_count,ore_continue,resource_secured,align_waited,public_route_live,prior_public_distance,public_route_released,excavation_route_used,enemy_yield_used,previous_enemy_yield,followup_attack_used,bridge_on,bridge_cancelled,extra_resume_used,first_resume_cost,wood_committed,wood_first_cost,wood_retry_used,last_wood_retry_distance,stalled_move,precall_left,precall_used,precall_moved,third_used,last_guided_cost,reuse_started,reuse_remaining=carr
        ob,_,h,alive,t,*_=c
        hn,prob,mask,pa,_=e.policy(par,h,ob,world,ROOTS[0],t)
        inv,_,_,_,front,front_known,front_mob,sleep,grid,_=extract(ob)
        v=ob[:,:1323].reshape(B,7,9,21)
        known=v[...,:17].sum(-1)>.5
        grid=j.where(known,grid,0)
        mobs=v[...,17:20].any(-1)
        danger=v[:,2:5,3:6,:][...,j.array([17,19,20])].any((1,2,3))
        face=ob[:,1339:1343].argmax(-1)+1
        goal,candidate,bad,table,furnace,_=facts(ob)
        public=j.concatenate([inv[:,:4],table[:,None],furnace[:,None]],axis=1)
        changed=(public!=previous_facts).any(1)
        retry_window=alive&~on&candidate&auto_gate(ob)&(iron_calls>0)
        ready=(t>=next_iron)|((event_gate!=0)&changed&(t>=next_iron-15))
        health_raw=ob[:,1335]*10
        health_integer=j.rint(health_raw)
        safe_raw=~danger&(health_raw>=3)
        safe_round=~danger&(health_integer>=3)
        safe=j.where((explore>=11)&((explore<23)),safe_round,safe_raw)
        blueprint=((explore>=30)&(explore<=35))|(explore>=37)
        threat_screen=(explore==33)|(explore==34)
        reserve_stock=(explore==32)|(explore==34)|(explore>=35)
        protect_skeleton=(explore==16)|(explore==17)|(explore==18)|blueprint
        protect_arrow=(explore==14)|protect_skeleton
        common=alive&~on&(iron_calls<iron_limit)&ready&candidate&auto_gate(ob)&((iron_calls==0)|(risk_gate==0)|safe)
        defer=(explore==12)&common&(iron_calls==0)&~safe_round
        defer_wood=(align_ablation==22)&common&(iron_calls==0)&wood_committed&~safe_round
        defer|=defer_wood
        # Compare gating at initialization while keeping the original global action budget.
        gate_query=(align_ablation==9)&common&~defer
        gate_grid=grid
        gate_occupied=v[...,17:21].any(-1)
        gate_budget=j.maximum(0,16-j.where(supply_enabled>=4,supply_spent,0))
        gate_distance,_=jax.lax.cond(
            gate_query.any(),
            lambda _:jax.pure_callback(plan_batch,(jax.ShapeDtypeStruct((B,),j.int32),jax.ShapeDtypeStruct((B,),j.int32)),
                gate_query,gate_grid,gate_occupied,j.zeros_like(gate_occupied),inv,face,mask,gate_budget,pa,False),
            lambda _:(j.zeros(B,j.int32),j.zeros(B,j.int32)),None)
        geometry_defer=gate_query&(gate_distance==0)
        first=common&~defer&~geometry_defer
        iron_calls+=first
        active=alive&(on|first)
        sh=j.where(first[:,None],0,sh)
        count=j.where(first,0,count)
        excavation_used=excavation_used&~first
        ns,logits,_=jax.lax.cond(active.any(),lambda _:NET.apply(sk,sh,ob,count),
                lambda _:(sh,j.where(mask,0.,-1e9),j.zeros(B)),None)
        sa=jax.vmap(jax.random.categorical)(e.keys(ROOTS[2],world,t),logits)
        blocked=j.isin(front,j.array([3,4,5,8,9,10,11,12,15,16]))
        repair_now=(repair!=0)&active&(sa==9)&blocked&front_known&((last_fail==face)|(repair==2))
        alternate=logits.at[:,9].set(-1e9)
        alt=jax.vmap(jax.random.categorical)(e.keys(ROOTS[2]+100,world,t),alternate)
        invalid=front_known&(blocked|(front==1)|front_mob)
        masked=logits.at[:,9].set(j.where(invalid,-1e9,logits[:,9]))
        masked=masked.at[:,8].set(j.where(invalid&(repair==5),-1e9,logits[:,8]))
        same_noise=jax.vmap(jax.random.categorical)(e.keys(ROOTS[2],world,t),masked)
        apply_mask=(repair>=4)&active
        repair_now=repair_now|(apply_mask&(same_noise!=sa))
        sa=j.where(apply_mask,same_noise,j.where(repair_now,alt,sa))
        plan,can_route,can_build,route_cost=jax.lax.cond(active.any(),
            lambda _:recovery(grid,mobs,front,front_mob,face,inv,table,furnace),
            lambda _:(j.zeros(B,j.int32),j.zeros(B,bool),j.zeros(B,bool),j.full(B,100,j.int32)),None)
        recover=((explore==3)|(explore==4)|(explore==6)|(explore>=11))&((explore<23))&active&~first&~goal&~bad&safe&(plan>0)&((explore==4)|(explore==6)|(explore>=11)|(stall>=2))
        sa=j.where(recover,plan,sa)
        static_wall=front_known&(blocked|(front==1))
        fallback_logits=logits.at[j.arange(B),face].set(j.where(static_wall,-1e9,logits[j.arange(B),face]))
        fallback_logits=fallback_logits.at[:,9].set(j.where(front_known&blocked,-1e9,fallback_logits[:,9]))
        movement=(explore==2)&active&(sa==face)&static_wall
        fallback=jax.vmap(jax.random.categorical)(e.keys(ROOTS[2],world,t),fallback_logits)
        sa=j.where(movement,fallback,sa)
        recover=recover|movement
        iron_budget=16-j.where(supply_enabled>=4,supply_spent,0)
        remaining=iron_budget-count
        armed=(((explore>=5)&(explore<23)&safe)|(blueprint&safe_round))&active&(iron_calls==1)&~goal&~bad
        funded=(inv[:,0]>=3)&(inv[:,1]>=2)&(inv[:,2]>=1)&(inv[:,3]>=1)
        free_to_try=armed&(pair_phase==0)&~pair_used&funded&~table&~furnace&~can_route&(remaining>=3)
        occupied=v[...,17:21].any(-1)
        def select_pair(_):
            valid=pair_layout(grid,occupied,face,mask)
            valid&=remaining[:,None,None]>=j.array([3,4,4,4,4])[None,:,None]
            risky=projectile_paths(v[...,20]>0,face)
            will_fire=short_fireline(v[...,19]>0,face)
            reached=reachable_stance_danger(v[...,j.array([17,19])].any(-1))
            choices=(valid&~(risky&protect_arrow)&~(will_fire&protect_skeleton)&~(reached&threat_screen)).reshape(B,20)
            return choices.any(1),choices.argmax(1)
        valid_pair,layout=jax.lax.cond(free_to_try.any(),select_pair,lambda _:(j.zeros(B,bool),j.zeros(B,j.int32)),None)
        long_test=((explore==13)|(explore==14)|(protect_skeleton&~blueprint))&free_to_try&~valid_pair&(count<3)&(remaining>=5)
        long_ok,long_cmd=jax.lax.cond(long_test.any(),lambda _:long_approach(grid,occupied,mask,remaining,v[...,20]>0,protect_arrow,v[...,19]>0,protect_skeleton),
            lambda _:(j.zeros(B,bool),j.zeros(B,j.int32)),None)
        long_walk=long_test&long_ok
        pair_start=free_to_try&valid_pair
        approach=layout//4
        current_side=j.where(pair_start,layout%4+1,pair_side)
        def can_stand(_):
            layout_ok=pair_layout(grid,occupied,face,mask,standing_only=True,side_only=current_side)
            risky=projectile_paths(v[...,20]>0,face)
            will_fire=short_fireline(v[...,19]>0,face)
            reached=reachable_stance_danger(v[...,j.array([17,19])].any(-1))
            return (layout_ok&~(risky&protect_arrow)&~(will_fire&protect_skeleton)&~(reached&threat_screen)).any((1,2))
        standing=jax.lax.cond(((pair_phase==1)&armed).any(),can_stand,lambda _:j.zeros(B,bool),None)
        begin_table=(pair_start&(approach==0))|((pair_phase==1)&armed&funded&standing&(remaining>=3))
        begin_walk=pair_start&(approach>0)
        adjacent_clear=j.isin(neighbors(grid)[:,3,4],j.array([2,6,7,13]))&(neighbors(occupied.astype(j.int32))[:,3,4]==0)
        side_index=j.clip(current_side-1,0,3)[:,None]
        side_ok=j.take_along_axis(adjacent_clear&mask[:,1:5],side_index,axis=1)[:,0]
        side_walk=(pair_phase==2)&armed&table&~furnace&side_ok&(inv[:,1]>=2)&(remaining>=2)
        front_valid=front_known&j.isin(front,j.array([2,6,7,13]))&~front_mob
        finish_furnace=(pair_phase==3)&armed&table&~furnace&front_valid&(inv[:,1]>=2)&(face==current_side)&mask[:,9]
        pair_exec=begin_walk|begin_table|side_walk|finish_furnace
        pair_action=j.where(begin_walk,approach,j.where(begin_table,8,j.where(side_walk,current_side,9)))
        sa=j.where(long_walk,long_cmd,j.where(pair_exec,pair_action,sa))
        stone_neighbor=(neighbors(grid)[:,3,4]==4)&(neighbors(occupied.astype(j.int32))[:,3,4]==0)
        front_stone=front_known&(front==4)&~front_mob&mask[:,5]
        isolated_mine=((explore==23)|(explore==24)|(explore>=31))&active&(iron_calls==1)&safe_round&~goal&~bad
        can_excavate=((((explore==18)|(explore==19))&armed)|isolated_mine)&table&~furnace&~can_route&~can_build&~pair_exec&~long_walk
        can_excavate&=~excavation_used&(inv[:,6]>0)&(inv[:,1]>=2)
        excavate=can_excavate&front_stone&(remaining>=2)
        angles=stone_neighbor&mask[:,1:5]
        turn=can_excavate&((explore==18)|(explore==19)|(explore==23))&~front_stone&(remaining>=3)&angles.any(1)
        a_cut=j.where(excavate,5,angles.argmax(1)+1)
        stance=DELTAS[1:]
        row,col=stance[:,0],stance[:,1]
        walkable=j.isin(grid,j.array([2,6,7,13]))&~occupied
        adjacent=walkable[:,3+row,4+col]
        placement=walkable[:,3+2*row,4+2*col]
        near=jax.lax.reduce_window(grid==11,False,jax.lax.bitwise_or,(1,3,3),(1,1,1),"SAME")
        options=adjacent&placement&near[:,3+row,4+col]&mask[:,1:5]
        hostile=v[...,j.array([17,19,20])].any(-1)
        danger_tiles=jax.lax.reduce_window(hostile,False,jax.lax.bitwise_or,(1,3,3),(1,1,1),"SAME")
        options&=~danger_tiles[:,3+row,4+col]
        site_start=((explore==39)|(explore>=40))&active&~site_attempt&~site_pending&safe_round&table&~furnace
        site_start&=~bad&(sa==9)&(front==11)&~pair_exec&~excavate&(inv[:,1]>=2)&(remaining>=2)&options.any(1)
        site_finish=((explore==39)|(explore>=40))&active&site_pending&safe_round&table&~furnace&~bad&can_build&mask[:,9]&~pair_exec
        furnace_near=jax.lax.reduce_window(grid==12,False,jax.lax.bitwise_or,(1,3,3),(1,1,1),"SAME")
        table_options=adjacent&placement&furnace_near[:,3+row,4+col]&mask[:,1:5]&~danger_tiles[:,3+row,4+col]
        reverse_start=(explore>=42)&active&~site_attempt&~site_pending&safe_round&furnace&~table
        reverse_start&=~bad&(sa==8)&(front==12)&~pair_exec&~excavate&(inv[:,0]>=3)&(remaining>=2)&table_options.any(1)
        reverse_finish=(explore>=42)&active&site_pending&safe_round&furnace&~table&~bad&can_build&mask[:,8]&~pair_exec
        rock_enabled=(explore>=41)&active&safe_round&table&~furnace&~bad&(inv[:,1]>=2)
        rock_begin=rock_enabled&~site_attempt&~site_pending&~pair_exec&~excavate&(sa==9)
        rock_begin&=(front==11)&~options.any(1)&(remaining>=3)&(inv[:,6]>0)&stone_neighbor.any(1)
        rock_choices=stone_neighbor&mask[:,1:5]
        rock_begin&=rock_choices.any(1)
        aim=rock_choices.argmax(1)+1
        rock_dig=rock_enabled&(rock_stage==1)&(face==rock_direction)&front_stone&(remaining>=2)&~pair_exec
        rock_place=rock_enabled&(rock_stage==2)&(face==rock_direction)&can_build&mask[:,9]&~pair_exec
        site_action=j.where(site_start,options.argmax(1)+1,j.where(site_finish,9,j.where(excavate|turn,a_cut,sa)))
        sa=j.where(rock_begin,aim,j.where(rock_dig,5,j.where(rock_place,9,site_action)))
        sa=j.where(reverse_start,table_options.argmax(1)+1,j.where(reverse_finish,8,sa))
        clear_recipe=(j.where(table&(sa==9)&~furnace,9,0)|j.where(furnace&(sa==8)&~table,8,0))
        clearable=(front==5)|((front==8)&(inv[:,6]>0))|((front==9)&(inv[:,7]>0))
        clear_start=(explore==43)&active&safe_round&~bad&~site_attempt&~site_pending&~pair_exec
        clear_start&=~rock_begin&~reverse_start&~can_route&(clear_recipe>0)&front_known&~front_mob&mask[:,5]
        clear_start&=clearable&(remaining>=2)&((clear_recipe==9)&(inv[:,1]>=2)|(clear_recipe==8)&(inv[:,0]>=3))
        clear_cmd=j.where(table&~furnace,9,8)
        clear_finish=(explore==43)&active&safe_round&~bad&(rock_stage==3)&(face==rock_direction)&~pair_exec
        clear_finish&=(table^furnace)&can_build&j.take_along_axis(mask,clear_cmd[:,None],1)[:,0]
        sa=j.where(clear_start,5,j.where(clear_finish,clear_cmd,sa))
        conflict=active&safe_round&~bad&table&~furnace&~pair_exec&~can_build&can_route
        conflict&=(sa==9)&front_stone&(inv[:,6]>0)&(inv[:,1]>=2)&(remaining>=2)
        go_stone=(path_conflict==1)&conflict&~excavation_used
        route_delta=DELTAS[j.clip(plan,0,4)]
        route_tile_hazard=danger_tiles[j.arange(B),3+route_delta[:,0],4+route_delta[:,1]]
        route_mask=j.take_along_axis(mask,j.clip(plan,0,4)[:,None],1)[:,0]
        go_route=(path_conflict==2)&conflict&(route_cost<=remaining)&(plan>=1)&(plan<=4)&route_mask&~route_tile_hazard
        use_certified=(path_conflict==4)&active&~goal&~bad&safe_round&~pair_exec&can_route
        use_certified&=(plan>=1)&(plan<=4)&route_mask&~route_tile_hazard&(route_cost<=remaining)
        go_route=go_route|use_certified
        sa=j.where(go_stone,5,j.where(go_route,plan,sa))
        ie=~(repair_now&(repair==3))&active&~goal&~bad&(count<iron_budget)&(sa!=13)&(sa!=16)
        pick=inv[:,8]>0
        seen=(grid==10).any((1,2))
        adj=neighbors(grid)[:,3,4]
        free=neighbors(mobs.astype(j.int32))[:,3,4]==0
        close=((adj==10)&free).any(-1)
        decoded_health=j.where(exact_health>0,j.rint(ob[:,1335]*10),ob[:,1335]*10)
        diamond_spend_before=dcount
        eligible=alive&pick&(inv[:,4]==0)&~sleep&~danger&(decoded_health>=3)&~active
        resume_slot=(dmode>=3)&dused&~don&(dcount>0)&(dcount<16)&eligible&seen
        resume_request=resume_slot&~guidance_resumed
        extra_request=resume_slot&guidance_resumed&~extra_resume_used&(dmode>=4)
        third_pending=resume_progress&resume_slot&guidance_resumed&extra_resume_used&~third_used
        guidance_event=eligible&seen&(dmode>0)&(~dused|don|resume_request|extra_request|third_pending)
        route,da,avoid,sight_changed,diamond_cost=jax.lax.cond(guidance_event.any(),
                   lambda _:guidance(grid,mobs,inv,face,v[...,20]>0,explore==17,keep_sight,16-dcount),
                   lambda _:(j.zeros(B,bool),j.zeros(B,j.int32),j.zeros(B,bool),j.zeros(B,bool),j.full(B,999,j.int32)),None)
        avoid=avoid&guidance_event
        # Probe a single direction at an observed mineral wall. No hidden coordinates.
        ores=j.isin(adj,j.array([4,8,9]))&free
        ph=j.where(ores.any(-1),ores.argmax(-1)+1,0)
        new=eligible&~dused&((dmode==2)&ph.astype(bool)&~seen|route)&((diamond_wait==0)|seen_last)
        heading=j.where(new,j.where(seen,0,ph),heading)
        hi=j.maximum(heading-1,0)[:,None]
        tile=j.take_along_axis(adj,hi,axis=-1)[:,0]
        clear=j.take_along_axis(free,hi,axis=-1)[:,0]
        probe=(dmode==2)&~seen&(heading>0)&clear&j.isin(tile,j.array([2,4,6,7,8,9,13]))
        probe_a=j.where((face==heading)&j.isin(tile,j.array([4,8,9])),5,heading)
        cmd=j.where(route,da,probe_a)
        shorter=diamond_cost<first_resume_cost
        fits=diamond_cost<=16-dcount
        permitted=((dmode==4)|((dmode==5)&shorter&fits)
                   |((dmode==6)&fits)|((dmode==7)&shorter))
        extra_start=extra_request&route&permitted
        third_start=third_pending&route&fits&(diamond_cost<=last_guided_cost)
        start_again=(resume_request&route)|extra_start|third_start
        de=(don|new|start_again)&eligible&(dcount<16)&(route|probe)&j.take_along_axis(mask,cmd[:,None],axis=1)[:,0]
        preserved_first=new&de&(first_guide_action>0)&(pa==5)&(cmd!=5)&(ob[:,1337]==0)
        mineral_can_dig=j.where(front==9,inv[:,7]>0,((front==4)|(front==8))&(inv[:,6]>0))
        preserved_first&=front_known&~front_mob&mask[:,5]&mineral_can_dig
        cmd=j.where(preserved_first,j.where(first_guide_action==1,pa,0),cmd)
        resumed=de&start_again
        actual_third=de&third_start
        last_guided_cost=j.where(de,diamond_cost,last_guided_cost)
        extra_resumed=de&extra_start
        first_resume_cost=j.where(resumed&~extra_resumed&~actual_third,diamond_cost,first_resume_cost)
        yy,xx=j.mgrid[-3:4,-4:5]
        mineral=j.isin(grid,j.array([4,8,9]))
        sides=j.stack([-xx,xx,-yy,yy],-1)
        density=(mineral[...,None]*(sides>0)*sides.clip(0,3)).sum((1,2))
        passable=free&j.isin(adj,j.array([2,4,6,7,8,9,13]))
        # Persist in the selected direction while the next cell can be crossed.
        pref=density+40*(expl_dir[:,None]==j.arange(1,5))
        direction=j.where(passable,pref,-1000).argmax(1)+1
        tile=j.take_along_axis(adj,(direction-1)[:,None],axis=1)[:,0]
        move=j.where((face==direction)&j.isin(tile,j.array([4,8,9])),5,direction)
        search=(explore==1)&eligible&~seen&~dused&~de&passable.any(1)&(expl_used<24)&((density.max(1)>0)|(expl_dir>0))
        breaks_recipe=((inv[:,0]-WOOD[pa])<1)|((inv[:,1]-STONE[pa])<1)
        direct=j.where(mask[:,13]&(~mask[:,16]|(prob[:,13]>=prob[:,16])),13,16)
        guard=(reserve_stock&pending_stock&alive&~active&goal&(safe_round|(((explore==38)|(explore>=40))&(pa>=11)&(pa<=16)))
               &(inv[:,8]==0)&(inv[:,11]==0)&(mask[:,13]|mask[:,16])&breaks_recipe&(pa!=13)&(pa!=16))
        allowed=mask&((((inv[:,0,None]-WOOD)>=1)&((inv[:,1,None]-STONE)>=1))
                      |(j.arange(17)[None,:]==13)|(j.arange(17)[None,:]==16))&(prob>0)
        def draw(_):
            return jax.vmap(jax.random.categorical)(e.keys(ROOTS[0],world,t),j.where(allowed,j.log(prob),-j.inf))
        sample=jax.lax.cond((guard&(explore==35)).any(),draw,lambda _:pa,None)
        replacement=j.where(explore==35,sample,direct)
        supply_candidate=(supply_enabled>0)&alive&~active&~de&~search&~sleep&safe_round
        supply_candidate&=(inv[:,3]>0)&(inv[:,8]==0)&(inv[:,11]==0)
        supply_ok,directed,supply_cmd,estimate,supply_tile=jax.lax.cond(supply_candidate.any(),
            lambda _:supply_action(grid,mobs,inv,face,mask,front,front_mob,front_known),
            lambda _:(j.zeros(B,bool),j.zeros(B,bool),j.zeros(B,j.int32),j.full(B,99,j.int32),j.zeros(B,j.int32)),None)
        four_materials=(inv[:,:4]>=1).all(1)
        budget_left=j.minimum(j.where(supply_used,supply_left,3),16-count-supply_spent)
        reserve_probe=(supply_enabled==5)&supply_candidate&four_materials&~auto_gate(ob)&(budget_left>0)
        need_wood_reserve=reserve_probe&~table&(inv[:,0]==2)
        need_stone_reserve=reserve_probe&~furnace&(inv[:,1]==1)&(inv[:,6]>0)
        def reserve_options(_):
            wood=j.full(B,5,j.int32)
            stone=j.full(B,4,j.int32)
            wood_ok,wood_cmd,wood_steps=ready_endpoint(grid,occupied,inv,face,mask,wood,budget_left)
            stone_ok,stone_cmd,stone_steps=ready_endpoint(grid,occupied,inv,face,mask,stone,budget_left)
            wood_ok&=need_wood_reserve
            stone_ok&=need_stone_reserve
            use_wood=wood_ok&(~stone_ok|(wood_steps<=stone_steps))
            return (wood_ok|stone_ok,j.where(use_wood,wood_cmd,stone_cmd),
                    j.where(use_wood,wood_steps,stone_steps),j.where(use_wood,wood,stone))
        topup,topup_cmd,topup_steps,topup_tile=jax.lax.cond((need_wood_reserve|need_stone_reserve).any(),reserve_options,
            lambda _:(j.zeros(B,bool),j.zeros(B,j.int32),j.full(B,99,j.int32),j.zeros(B,j.int32)),None)
        supply_ok|=topup
        supply_cmd=j.where(topup,topup_cmd,supply_cmd)
        estimate=j.where(topup,topup_steps,estimate)
        supply_tile=j.where(topup,topup_tile,supply_tile)
        directed=j.where(topup,topup_cmd==5,directed)
        supply_eligible=supply_candidate&supply_ok&(estimate<=3)&((supply_enabled<4)|(estimate+supply_spent+count<=16))
        prospective,certified_cmd,certified_steps=jax.lax.cond((supply_eligible&((supply_enabled==2)|(supply_enabled>=4))&~supply_used).any(),
            lambda _:ready_endpoint(grid,occupied,inv,face,mask,supply_tile,j.full(B,3,j.int32)),
            lambda _:(j.zeros(B,bool),j.zeros(B,j.int32),j.full(B,99,j.int32)),None)
        certified=prospective&(certified_cmd==supply_cmd)&(certified_steps==estimate)
        supply_start=supply_eligible&~supply_used&((supply_enabled==1)|certified|topup)
        allowance=j.where(supply_start,3,supply_left)
        supply_step=(supply_start|(supply_left>0))&supply_eligible&(estimate<=allowance)
        next_supply=j.where(supply_step&~directed,j.maximum(0,allowance-1),0)
        route_cap=j.minimum(j.where(precall_used,precall_left,15),15-supply_spent)
        precall_query=precall_walk&supply_candidate&~guard&~supply_step&candidate&~auto_gate(ob)
        precall_query&=(iron_calls==0)&((~precall_used)|(precall_left>0))&(route_cap>0)
        precall_query&=((grid==11)|(grid==12)).any((1,2))&extract(ob)[9]
        precall_dist,precall_act,precall_total=jax.lax.cond(precall_query.any(),
            lambda _:jax.pure_callback(precall_batch,(jax.ShapeDtypeStruct((B,),j.int32),jax.ShapeDtypeStruct((B,),j.int32),jax.ShapeDtypeStruct((B,),j.int32)),
                precall_query,grid,occupied,danger_tiles,mask,inv,route_cap,precall_checked),
            lambda _:(j.zeros(B,j.int32),j.zeros(B,j.int32),j.zeros(B,j.int32)),None)
        precall_move=precall_query&(precall_dist>0)
        precall_craft=precall_finish&precall_moved&supply_candidate&~guard&~supply_step&goal
        precall_craft&=(iron_calls==0)&(supply_spent<16)&(mask[:,13]|mask[:,16])&(pa!=13)&(pa!=16)
        precall_next=j.where(precall_move,j.where(precall_checked,precall_total-2,precall_dist-1),0)
        supply_cmd=j.where(precall_move,precall_act,j.where(precall_craft,direct,supply_cmd))
        supply_step|=precall_move|precall_craft
        planned=pair_exec|long_walk|recover|excavate|turn|go_stone|go_route
        planned|=site_start|site_finish|reverse_start|reverse_finish|rock_begin|rock_dig|rock_place|clear_start|clear_finish
        ordinary=ie&~planned
        sa_before_loop=sa
        back=j.array([0,2,1,4,3],j.int32)[j.clip(sa,0,4)]
        local_moves=j.isin(adj,j.array([2,6,7,13]))&free&mask[:,1:5]
        local_moves&=~danger_tiles[:,3+DELTAS[1:,0],4+DELTAS[1:,1]]
        would_walk=(sa>=1)&(sa<=4)&local_moves[j.arange(B),j.clip(sa-1,0,3)]
        cycle=ordinary&safe_round&~loop_used&would_walk
        cycle&=(last_three[:,0]==back)&(last_three[:,1]==sa)&(last_three[:,2]==back)
        repairing_wall=(path_conflict==43)&cycle&front_known&~front_mob&(front==4)&mask[:,5]
        repairing_wall&=(inv[:,6]>0)&funded&~table&~furnace&(remaining>=4)
        blocked_proposal=ordinary&((sa==8)|(sa==9))&invalid
        repeated_place=blocked_proposal&(failed_place_code==sa*10+face)&~loop_used&safe_round
        blocked_mode=(path_conflict>=49)&(path_conflict<=51)
        route_for_blocked=(path_conflict==50)|(path_conflict==51)
        path_mode=((path_conflict>=44)&(path_conflict<=46))|route_for_blocked
        early_station=(path_conflict==46)&first&~table&~furnace
        route_trigger=j.where(blocked_mode,route_for_blocked&repeated_place,cycle|early_station)
        station_search=path_mode&ordinary&safe_round&~goal&(route_trigger|(cycle_route_left>0))
        valid_cost,pose_action=jax.lax.cond(
            station_search.any(),
            lambda _:one_station_pose(grid,occupied,inv,face,mask,danger_tiles),
            lambda _:(j.full(B,99,j.int32),j.zeros(B,j.int32)),None)
        fixed_cap=j.where(cycle_route_left>0,cycle_route_left,valid_cost)
        route_cap=j.where(path_conflict==44,fixed_cap,remaining)
        route_exec=station_search&(valid_cost<=remaining)&(valid_cost<=route_cap)&(valid_cost<99)
        route_start=route_exec&(cycle_route_left==0)
        allow_resampling=(path_conflict==49)|(path_conflict==51)|(resample_placement!=0)
        blocked_logits=j.full_like(logits,-1e9).at[:,1:5].set(j.where(local_moves,logits[:,1:5],-1e9))
        blocked_move=jax.vmap(jax.random.categorical)(e.keys(ROOTS[2],world,t),blocked_logits)
        place_resample=allow_resampling&repeated_place&~route_exec&local_moves.any(1)
        repair_cycle=(((path_conflict==40)|(path_conflict==41))&cycle)|repairing_wall|route_start|place_resample
        different=local_moves&(j.arange(1,5)[None,:]!=sa[:,None])
        can_resample=(path_conflict==41)&different.any(1)
        # Reuse the exploration noise at the same tick and change only the support.
        cycle_logits=j.full_like(logits,-1e9).at[:,1:5].set(j.where(different,logits[:,1:5],-1e9))
        loop_action=jax.vmap(jax.random.categorical)(e.keys(ROOTS[2],world,t),cycle_logits)
        loop_retry=repair_cycle&can_resample
        loop_handoff=repair_cycle&~can_resample&~repairing_wall&~route_start&~place_resample
        sa=j.where(route_exec,pose_action,j.where(place_resample,blocked_move,
                j.where(repairing_wall,5,j.where(loop_retry,loop_action,sa))))
        ie&=~loop_handoff
        yield_to_policy=(path_conflict==5)&ie&danger
        a=j.where(guard,replacement,j.where(ie&~yield_to_policy,sa,j.where(de,cmd,j.where(search,move,j.where(supply_step,supply_cmd,pa)))))
        iron_options=(adj==9)&free&mask[:,1:5]
        has_iron=iron_observed|(inv[:,3]>0)
        mine_safe=alive&~active&~de&~search&~sleep&~has_iron&safe_raw&(inv[:,7]>0)
        can_turn=mine_safe&iron_options.any(1)&~((front==9)&~front_mob&front_known)
        turn_action=iron_options.argmax(1)+1
        turn_iron=((path_conflict==8)|((path_conflict>=14)&(path_conflict<=51)))&can_turn&~turn_used
        defer_alignment=(align_ablation==2)&turn_iron&~align_waited&(pa==5)&(front==4)&front_known&~front_mob
        defer_alignment&=(inv[:,1]>=9)&(inv[:,6]>0)&((inv[:,0]==0)|(inv[:,2]==0))&mask[:,5]
        turn_iron&=(align_ablation!=1)&~defer_alignment
        second_candidate=alive&~active&~supply_step&~de&~search&~guard&~sleep&safe_round
        second_candidate&=goal&(inv[:,11]>0)&(inv[:,8]==0)&(inv[:,4]==0)&mask[:,13]&~no_second_pick
        reverse_mode=(path_conflict==27)|(path_conflict==28)|(path_conflict==29)|(path_conflict==32)|(path_conflict==33)|(path_conflict==36)|(path_conflict==38)|(path_conflict==39)
        reverse_request=reverse_mode&(inv[:,8]>0)&(inv[:,11]==0)&((inv[:,4]==0)|(post_diamond_tools>0))
        reverse_request&=(path_conflict!=33)|~diamond_known
        short_dry_window=(water_route_limit>0)&resource_secured&(ob[:,1336]>0)&(ob[:,1337]==0)
        short_dry_window&=(inv[:,8]>0)&(inv[:,11]==0)&(decoded_health>=4)
        reverse_request&=~seen&~seen_last&(decoded_health>=4)&(ob[:,1336]>0)
        reverse_request&=(ob[:,1337]>0)|short_dry_window
        reverse_craft=reverse_request&alive&~active&~supply_step&~de&~search&~guard&~sleep&safe_round
        shared_left=16-count-supply_spent-travel_count-late_placed.astype(j.int32)-ore_count
        shared_mode=(path_conflict==32)|(path_conflict==33)|(path_conflict==36)|(path_conflict==38)|(path_conflict==39)
        within_budget=~shared_mode|(shared_left>=1)
        reverse_craft&=goal&mask[:,16]&~second_used&within_budget
        reverse_craft&=~short_dry_window|(shared_left>=1)
        try_visible=second_candidate&seen
        second_route,_,_,_,_=jax.lax.cond(try_visible.any(),
            lambda _:guidance(grid,mobs,inv,face,v[...,20]>0,False),
            lambda _:(j.zeros(B,bool),j.zeros(B,j.int32),j.zeros(B,bool),j.zeros(B,bool),j.full(B,999,j.int32)),None)
        second_visible=try_visible&second_route
        second_craft=~second_used&(((path_conflict==14)&second_candidate)|((path_conflict==15)&second_visible))
        travel_query=((path_conflict==16)|(path_conflict==17)|(path_conflict==20)|(path_conflict==21)|(path_conflict==22)|(path_conflict==23)|(path_conflict==24)|reverse_mode)&~goal&alive&~active&safe_round
        travel_query&=~sleep&~de&~search&~guard&~supply_step&~second_used&(~travel_used|travel_on)
        need_pick=(inv[:,11]>0)&(inv[:,8]==0)&(inv[:,4]==0)&~no_second_pick
        # Before starting a multi-step route, one unit could be lost to the
        # hidden hunger/thirst clocks. A margin of two keeps both positive.
        reserves=(ob[:,1336]>.15)&(ob[:,1337]>.15)
        starts_allowed=(path_conflict!=29)|travel_on|reserves
        want_sword=reverse_request&((path_conflict==28)|(path_conflict==29)|shared_mode)&starts_allowed
        want_sword&=(inv[:,4]==0)|(post_diamond_tools==2)
        travel_query&=(need_pick|want_sword)&(inv[:,:4]>=1).all(1)&(travel_count<3)
        def known_path(_):
            cmd,valid,_,cost=recovery(grid,occupied,front,front_mob,face,inv,table,furnace)
            return cmd,valid,cost
        travel_cmd,travel_valid,travel_cost=jax.lax.cond(travel_query.any(),known_path,
            lambda _:(j.zeros(B,j.int32),j.zeros(B,bool),j.full(B,100,j.int32)),None)
        landing=DELTAS[j.clip(travel_cmd,0,4)]
        danger_next=danger_tiles[j.arange(B),3+landing[:,0],4+landing[:,1]]
        travel_step=travel_query&travel_valid&(travel_cmd>=1)&(travel_cmd<=4)&~danger_next
        travel_step&=(travel_cost<=3-travel_count)&j.take_along_axis(mask,travel_cmd[:,None],1)[:,0]
        travel_step&=~shared_mode|(travel_cost+1<=shared_left)
        travel_step&=~short_dry_window|((travel_cost+travel_count<=water_route_limit)&(travel_cost+1<=shared_left))
        place_type=j.where(table,9,8)
        reserve_one=j.where(table,inv[:,1]>=2,inv[:,0]>=3)
        front_clear=front_known&~front_mob&j.isin(front,j.array([2,6,7,13]))
        placement_allowed=j.take_along_axis(mask,place_type[:,None],1)[:,0]
        station_place=((path_conflict==23)|(path_conflict==24)|reverse_mode)&travel_query&~travel_step&~travel_on&~travel_used
        station_place&=(table^furnace)&reserve_one&front_clear&placement_allowed
        station_place&=~shared_mode|(shared_left>=2)
        station_place&=~short_dry_window|(shared_left>=2)
        # Use the original routing decision for installation eligibility.
        # A suppressed move leaves control with PPO instead of causing a build.
        relative=DELTAS[face]
        front_y=3+relative[:,0]
        front_x=4+relative[:,1]
        arrow_neighbours=neighbors((v[...,20]>.5).astype(j.int32))
        predicted_site_impact=(arrow_neighbours[j.arange(B),front_y,front_x]==1).any(1)
        skeleton_neighbors=neighbors((v[...,19]>.5).astype(j.int32))
        predicted_spawn_site=(skeleton_neighbors[j.arange(B),front_y,front_x]==1).any(1)
        skip_spawn_site=(path_conflict==39)&station_place&predicted_spawn_site
        skip_projectile_site=((path_conflict==38)|(path_conflict==39))&station_place&predicted_site_impact
        skip_projectile_site|=skip_spawn_site
        station_place&=~skip_projectile_site
        suppressed_travel=(path_conflict==36)&want_sword&travel_step
        travel_step&=~suppressed_travel
        arrived=travel_on&second_candidate
        natural_step=DELTAS[j.clip(pa,0,4)]
        natural_y=3+natural_step[:,0]
        natural_x=4+natural_step[:,1]
        walkable=j.isin(grid[j.arange(B),natural_y,natural_x],j.array([2,6,7,13]))
        natural_moves=(pa>=1)&(pa<=4)&walkable&~mobs[j.arange(B),natural_y,natural_x]
        near_table=jax.lax.reduce_window(grid==11,False,jax.lax.bitwise_or,(1,3,3),(1,1,1),"SAME")
        stays=near_table[j.arange(B),natural_y,natural_x]&furnace_near[j.arange(B),natural_y,natural_x]
        leaving=arrived&natural_moves&~stays
        window_left=j.where(arrived,4,craft_window)
        window_open=((path_conflict==21)|(path_conflict==22))&(window_left>0)&second_candidate&~second_used
        other_tool=(pa>=11)&(pa<=16)&(pa!=13)&j.take_along_axis(mask,pa[:,None],1)[:,0]
        iron_recipe_cost=(pa==16).astype(inv.dtype)
        recipe_lost=other_tool&(((inv[:,0]-WOOD[pa])<1)|((inv[:,1]-STONE[pa])<1)|
                                ((inv[:,2]-iron_recipe_cost)<1)|((inv[:,3]-iron_recipe_cost)<1))
        resource_trigger=window_open&(path_conflict==22)&recipe_lost
        window_trigger=(window_open&natural_moves&~stays)|resource_trigger
        second_craft|=((path_conflict==17)|(path_conflict==23)|reverse_mode|((path_conflict==24)&(travel_count>0))|((path_conflict==20)&leaving))&arrived&~second_used
        second_craft|=window_trigger
        second_craft&=within_budget
        next_window=j.where(window_open&~second_craft&(pa!=13),j.maximum(0,window_left-1),0)
        a=j.where(reverse_craft,16,j.where(second_craft,13,j.where(station_place,place_type,j.where(travel_step,travel_cmd,j.where(turn_iron,turn_action,a)))))
        ore_candidate=(second_ore>0)&alive&~active&~de&~search&~guard&~supply_step&~sleep&safe_round
        ore_candidate&=(inv[:,8]>0)^(inv[:,11]>0)
        need_wood=(inv[:,0]==0)&(inv[:,1:4]>=1).all(1)
        need_iron=(inv[:,3]==0)&(inv[:,:3]>=1).all(1)&(inv[:,7]>0)
        collect_wood=(second_ore>=3)&need_wood
        collect_iron=(second_ore!=3)&need_iron
        ore_candidate&=collect_wood|collect_iron
        ore_candidate&=((ore_count==0)|ore_continue)&(ore_count<3)&(shared_left>=2)
        ore_ok,ore_front,ore_action,ore_cost,ore_target=jax.lax.cond(ore_candidate.any(),
            lambda _:supply_action(grid,occupied|danger_tiles,inv,face,mask,front,front_mob,front_known,~collect_wood),
            lambda _:(j.zeros(B,bool),j.zeros(B,bool),j.zeros(B,j.int32),j.full(B,99,j.int32),j.zeros(B,j.int32)),None)
        exact_mode=second_ore>=5
        exact_legal,exact_action,exact_cost,ppo_resource_cost=jax.lax.cond(
            exact_mode&ore_candidate.any(),
            lambda _:resource_facing_route(grid,occupied|danger_tiles,face,mask,ore_target,pa,second_ore==6),
            lambda _:(j.zeros(B,bool),j.zeros(B,j.int32),j.full(B,99,j.int32),j.full(B,99,j.int32)),None)
        ore_ok=j.where(exact_mode,ore_ok&exact_legal,ore_ok)
        ore_action=j.where(exact_mode,exact_action,ore_action)
        ore_cost=j.where(exact_mode,exact_cost,ore_cost)
        ore_use=ore_candidate&ore_ok&accepts_resource_route(second_ore,ore_front)
        ore_use&=(ore_count+ore_cost<=3)&(ore_cost+1<=shared_left)
        ore_landing=DELTAS[j.clip(ore_action,0,4)]
        ore_use&=(ore_action==5)|~danger_tiles[j.arange(B),3+ore_landing[:,0],4+ore_landing[:,1]]
        a=j.where(ore_use,ore_action,a)
        expl_dir=j.where(search,direction,expl_dir)
        expl_used+=search
        route_query=(align_ablation>=4)&ie&ordinary&~goal&~bad&safe_round&~guard
        closed_retry=(repeat_no_danger|repeat_danger)&ordinary&~goal&~bad&~guard
        closed_retry&=(~danger|repeat_danger)&table&~furnace&(a==9)&front_known&blocked
        closed_retry&=(failed_place_code==90+face)&(stall>=1)&(remaining>=1)&(inv[:,1]>=2)
        certified_cycle=cycle_route_recovery&cycle&~goal&~bad&~guard&~public_route_live
        certified_cycle&=(remaining>=2)&(a==sa_before_loop)
        route_query|=closed_retry|certified_cycle
        route_query&=~((align_ablation==5)&public_route_released)
        route_query&=((count==0)|(stall>=2)|cycle|public_route_live)&(remaining>=1)
        expanded_danger=jax.lax.reduce_window(
            danger_tiles, False, jax.lax.bitwise_or, (1,3,3), (1,1,1), "SAME")
        route_danger=j.where(align_ablation==6,expanded_danger,danger_tiles)
        public_distance,public_action=jax.lax.cond(
            route_query.any(),
            lambda _:jax.pure_callback(plan_excavation_batch,(jax.ShapeDtypeStruct((B,),j.int32),jax.ShapeDtypeStruct((B,),j.int32)),
                                       route_query,grid,occupied,route_danger,inv,face,mask,remaining,a,align_ablation==7, ((align_ablation==10)|certified_cycle)&~excavation_route_used&(inv[:,6]>0)),
            lambda _:(j.zeros(B,j.int32),j.zeros(B,j.int32)),None)
        front_ix=DELTAS[face]
        known_place=front_valid & ~danger_tiles[j.arange(B),3+front_ix[:,0],4+front_ix[:,1]]
        known_place&=~occupied[j.arange(B),3+front_ix[:,0],4+front_ix[:,1]]
        candidate_stone=stone_neighbor&mask[:,1:5]&~danger_tiles[:,3+row,4+col]
        candidate_stone&=(j.arange(1,5)[None,:]!=face[:,None])
        table_seed=((align_ablation>=11)&((align_ablation<=14)|(align_ablation==17)|(align_ablation==18)|((align_ablation==19)|(align_ablation==20)|(align_ablation==22)|(align_ablation==28)|(align_ablation==30)|((align_ablation==31)|(align_ablation==33)|(align_ablation==60)|(align_ablation==61)))))&route_query&(public_distance==0)&~table&~furnace&~excavation_route_used
        table_seed&=known_place&mask[:,8]&funded&(inv[:,6]>0)&candidate_stone.any(1)&(remaining>=4)
        public_distance=j.where(table_seed,4,public_distance)
        public_action=j.where(table_seed,8,public_action)
        public_route_step=route_query&(public_distance>0)&(public_distance<=remaining)
        failed_progress=(align_ablation==5)&public_route_live&(
            ~public_route_step|(public_distance>=prior_public_distance))
        public_route_step&=~failed_progress
        route_dig=public_route_step&(public_action==5)
        cycle_certified_action=certified_cycle&public_route_step
        repeat_route=closed_retry&public_route_step
        finish_query=public_route_step
        prefinish_action=a
        finish_action=public_action
        finish_override=public_route_step&(a!=public_action)
        a=j.where(public_route_step,public_action,a)
        target_hostile=(v[j.arange(B),3+front_ix[:,0],4+front_ix[:,1],17]>0)|(v[j.arange(B),3+front_ix[:,0],4+front_ix[:,1],19]>0)
        target_hostile=target_hostile.astype(bool)
        blocked_furnace=ie&table&~furnace&(a==9)&(pa==5)&mask[:,5]&target_hostile
        blocked_furnace&=front_known&j.isin(front,j.array([2,6,7,13]))&(inv[:,1]>=2)&(stall>=1)&(health_integer>=3)
        enemy_yield=blocked_furnace&(((align_ablation==13)|(align_ablation==14)|(align_ablation==17)|(align_ablation==18)|((align_ablation==19)|(align_ablation==20)|(align_ablation==22)|(align_ablation==28)|(align_ablation==30)|((align_ablation==31)|(align_ablation==33)|(align_ablation==60)|(align_ablation==61))))|((align_ablation==12)&~enemy_yield_used))
        followup_attack=(align_ablation==14)&previous_enemy_yield&~followup_attack_used&ie
        followup_attack&=table&~furnace&target_hostile&(pa==5)&mask[:,5]&(a>=1)&(a<=4)
        followup_attack&=front_known&j.isin(front,j.array([2,6,7,13]))&(inv[:,1]>=2)&(health_integer>=3)
        bridge_query=((align_ablation==17)|(align_ablation==18)|((align_ablation==19)|(align_ablation==20)|(align_ablation==22)|(align_ablation==28)|(align_ablation==30)|((align_ablation==31)|(align_ablation==33)|(align_ablation==60)|(align_ablation==61))))&supply_candidate&~supply_step
        bridge_query&=(iron_calls==0)&~table&(inv[:,1]>=2)&(inv[:,2]>0)&(inv[:,0]>0)&(inv[:,0]<3)
        try_bridge_again=((align_ablation==30)|((align_ablation==31)|(align_ablation==33)|(align_ablation==60)|(align_ablation==61)))&wood_committed&~bridge_on&~wood_retry_used
        try_bridge_again&=bridge_query&~bridge_cancelled
        try_bridge_again&=~(((align_ablation==33)|(align_ablation==60)|(align_ablation==61))&(pa==8)&(a==8)&mask[:,8])
        bridge_query&=(((inv[:,0]==1)&~supply_used)|bridge_on|try_bridge_again)&~bridge_cancelled
        empty_wood_query=zero_reserve&supply_candidate&~supply_step&(iron_calls==0)
        empty_wood_query&=~table&(inv[:,1]>=2)&(inv[:,2]>0)&(inv[:,0]==0)&(~supply_used|bridge_on)&~bridge_cancelled
        bridge_query|=empty_wood_query
        padded_risk=j.pad(danger_tiles,((0,0),(1,1),(1,1)),constant_values=False)
        next_danger=(danger_tiles|padded_risk[:,:7,1:10]|padded_risk[:,2:9,1:10]
                    |padded_risk[:,1:8,:9]|padded_risk[:,1:8,2:11])
        running_retry=bridge_on&wood_retry_used
        expanded_retry=(align_ablation==61)&(try_bridge_again|running_retry)
        reserve_risk=j.where((expanded_retry|empty_wood_query)[:,None,None],next_danger,danger_tiles)
        wood_deficit=3-inv[:,0]
        omitted_query=bridge_query&(((grid==5).sum((1,2))<wood_deficit)|(16-supply_spent<wood_deficit+3))
        bridge_query&=~(use_wood_prefilter&omitted_query)
        wood_callback_live=j.broadcast_to(bridge_query.any(),(B,))
        reserve_distance,reserve_action=jax.lax.cond(
            bridge_query.any(),
            lambda _:jax.pure_callback(reserve_batch,(jax.ShapeDtypeStruct((B,),j.int32),jax.ShapeDtypeStruct((B,),j.int32)),
                bridge_query,grid,occupied,reserve_risk,inv,face,mask,16-supply_spent,(align_ablation==18)|empty_wood_query,(align_ablation==28)|try_bridge_again|empty_wood_query,empty_wood_query,j.where(reserve_ppo_ties&empty_wood_query,pa,0)),
            lambda _:(j.zeros(B,j.int32),j.zeros(B,j.int32)),None)
        wood_bridge=bridge_query&(reserve_distance>0)
        wood_bridge&=~try_bridge_again|(align_ablation==30)|(reserve_distance<wood_first_cost)
        wood_bridge&=~((align_ablation==60)&running_retry&(reserve_distance>=last_wood_retry_distance))
        bridge_landing=DELTAS[j.clip(reserve_action,0,4)]
        landing_exposed=next_danger[j.arange(B),3+bridge_landing[:,0],4+bridge_landing[:,1]]
        bridge_guard=((align_ablation==19)|(align_ablation==20)|(align_ablation==22)|(align_ablation==28)|(align_ablation==30)|((align_ablation==31)|(align_ablation==33)|(align_ablation==60)|(align_ablation==61)))&wood_bridge&(reserve_action>=1)&(reserve_action<=4)
        bridge_guard&=(reserve_action!=a)&landing_exposed
        wood_bridge&=~bridge_guard
        wood_retry=wood_bridge&try_bridge_again
        wood_first_cost=j.where(wood_bridge&~wood_committed,reserve_distance,wood_first_cost)
        a=j.where(wood_bridge,reserve_action,a)
        before_enemy_yield=a
        tree_release=preserve_tree_action&(wood_retry_used|unconditioned_tree_action)&ie&(iron_calls==1)&table&~furnace
        tree_release&=(a==9)&(pa==5)&mask[:,5]&front_known&(front==5)
        tree_release&=~occupied[j.arange(B),3+front_ix[:,0],4+front_ix[:,1]]
        tree_release&=(remaining>=2)&(inv[:,1]>=2)
        table_tree_release=table_tree_recovery&ordinary&~table&(a==8)&(pa==5)&mask[:,5]
        table_tree_release&=front_known&(front==5)&~front_mob&(stall>=1)
        table_tree_release&=(inv[:,0]>=3)&(inv[:,1]>=2)&(remaining>=4)
        furnace_ore_yield=furnace_ore_recovery&ordinary&table&~furnace&(a==9)&(pa==5)&mask[:,5]
        furnace_ore_yield&=(front==8)&front_known&~front_mob&(inv[:,6]>0)
        furnace_ore_yield&=(failed_place_code==90+face)&(inv[:,1]>=2)&(remaining>=3)
        station_stone_yield=stone_before_station&ordinary&~goal&(pa==5)&mask[:,5]
        station_stone_yield&=(front==4)&front_known&~front_mob&(inv[:,6]>0)&(stall>=1)
        table_stone=(a==8)&~table&(inv[:,0]>=3)&(inv[:,1]>=2)&(remaining>=4)
        furnace_stone=(a==9)&table&~furnace&(inv[:,1]>=2)&(remaining>=3)
        station_stone_yield&=table_stone|furnace_stone
        a=j.where(enemy_yield|followup_attack|tree_release|table_tree_release|furnace_ore_yield|station_stone_yield,pa,a)
        move_proposal=a
        known_stone=(front==4)&(inv[:,6]>0)&~occupied[j.arange(B),3+front_ix[:,0],4+front_ix[:,1]]
        move_yield=(yield_move_to_mining|yield_move_to_attack)&ie&(iron_calls==1)&(pa==5)&mask[:,5]
        move_yield&=(a>=1)&(a<=4)&(a==face)&(stalled_move==a)&(remaining>=2)&front_known
        move_yield&=known_stone|(yield_move_to_attack&target_hostile)
        a=j.where(move_yield,pa,a)
        probed_action=a
        support_candidate=(shortest_public|protect_support)&ordinary&~goal&~bad&safe_round
        support_candidate&=~sleep&~guard&~(table&furnace)&~wood_bridge&(remaining>=2)
        support_candidate&=((a>=1)&(a<=5))|(a==8)|(a==9)
        support_distance,support_action,can_keep=jax.lax.cond(
            support_candidate.any(),
            lambda _:jax.pure_callback(route_support_batch,
                (jax.ShapeDtypeStruct((B,),j.int32),jax.ShapeDtypeStruct((B,),j.int32),jax.ShapeDtypeStruct((B,),bool)),
                support_candidate,grid,occupied,danger_tiles,inv,face,mask,remaining,a,inv[:,6]>0),
            lambda _:(j.zeros(B,j.int32),j.zeros(B,j.int32),j.zeros(B,bool)),None)
        support_override=support_candidate&(support_distance>0)&(support_action!=a)
        support_override&=shortest_public|(protect_support&~can_keep)
        a=j.where(support_override,support_action,a)
        blocked_table_yield=avoid_impossible_furnace&ie&~yield_to_policy&~guard&table&~furnace&(a==9)
        blocked_table_yield&=front_known&(front==11)&(last_fail==face)&mask[j.arange(B),pa]&(pa>=1)&(pa<=4)
        a=j.where(blocked_table_yield,pa,a)
        tree_clear=clear_furnace_tree&ie&~yield_to_policy&~guard&table&~furnace&(a==9)
        tree_clear&=front_known&(front==5)&(last_fail==face)&mask[:,5]
        tree_clear&=(inv[:,1]>=2)&(remaining>=3)&(health_integer>=3)
        tree_clear&=~occupied[j.arange(B),3+front_ix[:,0],4+front_ix[:,1]]
        a=j.where(tree_clear,5,a)
        reuse_begin=~reuse_started&table&(inv[:,0]==0)&(grid==5).any((1,2))
        reuse_live=reuse_started&(reuse_remaining>0)
        reuse_cap=j.minimum(16-supply_spent-count,j.where(reuse_live,reuse_remaining,16))
        reuse_query=reuse_existing_table&supply_candidate&~active&~ie&~guard&~wood_bridge&~supply_step
        reuse_query&=(iron_calls==0)&(a==pa)&(inv[:,1]>=1+~furnace)&(inv[:,2]>0)&(reuse_cap>=2)
        reuse_query&=reuse_begin|reuse_live
        reuse_cost,reuse_action=jax.lax.cond(
            reuse_query.any(),
            lambda _:jax.pure_callback(reuse_batch,(jax.ShapeDtypeStruct((B,),j.int32),jax.ShapeDtypeStruct((B,),j.int32)),
                reuse_query,grid,occupied,danger_tiles,inv,face,mask,reuse_cap,a,retain_wood_target),
            lambda _:(j.zeros(B,j.int32),j.zeros(B,j.int32)),None)
        reuse_step=reuse_query&(reuse_cost>0)&(reuse_action>0)
        mine_visible=(((front==4)|(front==8))&(inv[:,6]>0))|((front==9)&(inv[:,7]>0))
        mineral_yield=mineral_ppo_yield&reuse_step&(pa==5)&mask[:,5]&front_known&~front_mob&mine_visible
        reuse_step&=~mineral_yield
        a=j.where(reuse_step,reuse_action,a)
        next_reuse_remaining=j.where(reuse_step,reuse_cost-1,0)
        supply_step|=reuse_step
        nc,tr=e.transition(c,hn,a,world,ROOTS[1],(ie&~yield_to_policy)|de|search|guard|supply_step|turn_iron|second_craft|travel_step|station_place|reverse_craft|ore_use|wood_bridge)
        after=extract(nc[0])
        last_fail=j.where(ie&(sa==9)&blocked&(front==after[4])&after[5],face,0)
        completed=ie&facts(nc[0])[0]&~tr["done"]
        count+=ie
        keep=ie&~completed&nc[3]&(count<iron_budget)
        end=active&~keep
        next_iron=j.where(end,t+delay+1,next_iron)
        ni,nt,nf,*_=extract(nc[0])
        station_built=station_place&nt&nf&j.where(place_type==8,
            (ni[:,0]==inv[:,0]-2)&(ni[:,1]==inv[:,1]),
            (ni[:,1]==inv[:,1]-1)&(ni[:,0]==inv[:,0]))
        target_increase=j.where(collect_wood,ni[:,0]>inv[:,0],ni[:,3]>inv[:,3])
        ore_success=ore_use&(a==5)&target_increase
        still_missing=j.where(collect_wood,ni[:,0]==0,ni[:,3]==0)
        moved=(tr["position"]!=tr["post_position"]).any(1)
        # Only observable pre-action neighbourhood and issued movement enter the history.
        public_walk=(a>=1)&(a<=4)&local_moves[j.arange(B),j.clip(a-1,0,3)]
        record_step=ordinary&ie&public_walk&~loop_retry
        last_three_next=j.where(record_step[:,None],j.concatenate([last_three[:,1:],a[:,None]],1),0)
        built_table=begin_table&ie&nt&(ni[:,0]==inv[:,0]-2)&(ni[:,1]==inv[:,1])
        built_furnace=finish_furnace&ie&(ni[:,1]==inv[:,1]-1)&(ni[:,0]==inv[:,0])
        made=(ni[:,:4]!=inv[:,:4]).any(1)|(table!=nt)|(furnace!=nf)
        phase_next=j.where(begin_walk&ie&moved,1,j.where(built_table,2,j.where(side_walk&ie&moved,3,0)))
        prior_failed=j.where(blocked_proposal&ie&(a==sa_before_loop)&~moved&~made,sa_before_loop*10+face,0)
        stall=j.where(ie&~moved&~made,j.where(first,1,stall+1),0)
        nextfacts=j.concatenate([ni[:,:4],nt[:,None],nf[:,None]],axis=1)
        previous_facts=j.where(end[:,None],nextfacts,previous_facts)
        dcount+=de
        don=de&nc[3]&(dcount<16)&~tr["new_achievements"][:,19]
        rec=j.stack([alive,tr["reward"],first,first&(iron_calls>1),ie,completed,new,de,
                     alive&pick&seen,alive&pick&close,alive&pick&(front==10),
                     alive&pick&(front==10)&(a==5),de&(cmd!=pa),
                     *[tr["new_achievements"][:,i] for i in range(22)]],-1)
        # End codes: postgoal, environmental terminal, step limit, pre-goal, lost resources/sleep, craft handoff.
        reason=j.where(completed,1,j.where(tr["done"],2,j.where(count>=iron_budget,3,j.where(loop_handoff,7,j.where(goal,4,j.where(bad,5,6))))))
        required=j.array([1,1,1,1])+j.stack(
            [2*(~table),~furnace,j.zeros_like(table),j.zeros_like(table)],axis=1)
        actual_scope=extract(ob)
        extra=j.stack([alive,first,end,new,de,ie,retry_window,pick&alive,seen&pick&alive,route&eligible,close&pick&alive,
             tr["new_achievements"][:,19],tr["new_achievements"][:,20],tr["new_achievements"][:,21],
             reason,count,iron_calls,table,furnace,danger,sleep,ob[:,1335]*10,ob[:,1336]*10,ob[:,1337]*10,ob[:,1338]*10,
             inv[:,0],inv[:,1],inv[:,2],inv[:,3],changed,(ie&~yield_to_policy)&(sa!=pa),de&(cmd!=pa),eligible,
             (front==10)&alive&pick,completed,tr["reward"],alive&(tr["done"]),pa,a,repair_now,search,moved,made,can_route,can_build,recover,stall,tr["position"][:,0],tr["position"][:,1],pair_start,pair_exec,pair_phase,built_table,built_furnace,health_integer,safe_round&~safe_raw&active,defer,long_walk,avoid,excavate,turn,guard,site_start,site_finish,rock_begin,rock_dig,rock_place,reverse_start,reverse_finish,clear_start,clear_finish,supply_start,supply_step,supply_step&(a!=pa),supply_tile,estimate,(ni[:,:4]>=1).all(1)&~(inv[:,:4]>=1).all(1),topup&supply_step,resumed,c[1].player_health,decoded_health,go_stone&ie,go_route&ie,route_cost,yield_to_policy,turn_iron,turn_iron&(a!=pa),tr["new_achievements"][:,18],second_candidate,second_visible,second_craft,second_craft&(a!=pa),second_craft&(ni[:,8]>inv[:,8]),second_craft&(ni[:,:4]==inv[:,:4]-1).all(1),inv[:,11],ni[:,11],travel_step,travel_step&(a!=pa),travel_step&moved,arrived,travel_cost,table,furnace,leaving,window_open,window_trigger,window_left,resource_trigger,recipe_lost,ni[:,0],ni[:,1],ni[:,2],ni[:,3],station_place,station_built,station_place&(a!=pa),reverse_request,reverse_craft,reverse_craft&(a!=pa),reverse_craft&(ni[:,11]>inv[:,11])&(ni[:,8]==inv[:,8]),reverse_craft&(ni[:,:4]==inv[:,:4]-1).all(1),shared_left,diamond_known,suppressed_travel,skip_projectile_site,predicted_site_impact,skip_spawn_site,predicted_spawn_site,repair_cycle,loop_retry,loop_handoff,sa_before_loop,last_three[:,0],last_three[:,1],last_three[:,2],repairing_wall,front,after[4],route_exec,route_start,valid_cost,route_cap,nt,nf,early_station,station_search,repeated_place,place_resample,failed_place_code,preserved_first,sight_changed&de,don,dused,dcount,decoded_health,face,(grid==10).any((1,2)),inv[:,8],inv[:,11],inv[:,4],mask[:,13],mask[:,16],goal,(inv[:,4]>0)&reverse_craft,(inv[:,4]>0)&want_sword&(travel_step|station_place),ore_use,ore_use&(a!=pa),ore_success,ore_count,ore_cost,ore_use&collect_wood,ore_success&collect_wood,ppo_resource_cost,short_dry_window&(reverse_craft|station_place|travel_step),defer_alignment,finish_query,finish_override,prefinish_action,finish_action,public_distance,geometry_defer,gate_distance,route_dig,table_seed,enemy_yield,target_hostile,before_enemy_yield,followup_attack,wood_bridge,reserve_distance,bridge_guard,defer_wood,wood_retry,wood_first_cost,diamond_cost,first_resume_cost,extra_resumed,tree_release,repeat_route,move_yield,move_proposal,known_stone,wood_callback_live,omitted_query,bridge_query,table_tree_release,cycle_certified_action,furnace_ore_yield,station_stone_yield,support_candidate,support_distance,support_action,can_keep,support_override,probed_action,candidate,auto_gate(ob),common,goal,actual_scope[3],actual_scope[9],
             *[required[:,i] for i in range(4)],(grid==5).sum((1,2)),(grid==11).sum((1,2)),(grid==12).sum((1,2)),
             inv[:,6],supply_candidate,supply_used,supply_left,supply_spent,supply_ok,estimate,prospective,certified,supply_start,safe_round,precall_move,precall_craft,precall_dist,precall_total,precall_query,route_cap,precall_left,precall_used,
             diamond_spend_before,dused,don,resume_request|extra_request,guidance_event&eligible,guidance_event,resume_request,extra_request,fits,permitted,first_resume_cost,actual_third,third_pending,last_guided_cost,blocked_table_yield,tree_clear,empty_wood_query&wood_bridge,wood_bridge&(a!=pa),empty_wood_query,reserve_distance,reserve_action,16-supply_spent,*[tr['ledger'][:,i] for i in range(4)],
             (grid==8).sum((1,2)),*[tr["new_achievements"][:,i] for i in range(22)],*[mask[:,i] for i in range(1,6)],*[danger_tiles.reshape(B,63)[:,i] for i in range(63)],
             *[grid.reshape(B,63)[:,i] for i in range(63)],*[occupied.reshape(B,63)[:,i] for i in range(63)],reuse_step,reuse_cost,mineral_yield],-1)
        return (nc,j.where(active[:,None],ns,sh),keep,iron_calls,count,next_iron,dused|new,don,dcount,heading,
                previous_facts,pick&seen,last_fail,expl_used,expl_dir,stall,j.where(keep,phase_next,0),current_side,pair_used|pair_start,excavation_used|(ie&(excavate|go_stone)),completed&(pair_exec|(explore>=36)),site_attempt|((site_start|rock_begin|reverse_start|clear_start)&ie),(site_start|reverse_start)&ie&moved,j.where(rock_begin&ie&~moved,1,j.where(rock_dig&ie,2,j.where(clear_start&ie,3,0))),j.where(rock_begin,aim,j.where(clear_start,face,rock_direction)),supply_used|supply_start|wood_bridge|reuse_step,next_supply,supply_spent+supply_step+wood_bridge,guidance_resumed|resumed,iron_observed|tr["new_achievements"][:,18],turn_used|turn_iron,second_used|second_craft|reverse_craft,travel_used|travel_step|station_place,travel_step|station_built,travel_count+travel_step,next_window,late_placed|station_place,diamond_known|(pick&seen&alive),last_three_next,loop_used|repair_cycle,j.where(route_exec&ie&keep,j.maximum(route_cap-1,0),0),prior_failed,ore_count+ore_use,ore_use&(a!=5)&still_missing,resource_secured|ore_success,align_waited|defer_alignment,public_route_step&keep,public_distance,(public_route_released|failed_progress)&keep,(excavation_route_used|route_dig|table_seed)&keep,(enemy_yield_used|enemy_yield)&keep,enemy_yield&keep,(followup_attack_used|followup_attack)&keep,wood_bridge,bridge_cancelled|((align_ablation==20)&bridge_guard),extra_resume_used|extra_resumed,first_resume_cost,wood_committed|wood_bridge,wood_first_cost,wood_retry_used|wood_retry,j.where(wood_bridge&(running_retry|wood_retry),reserve_distance,last_wood_retry_distance),j.where(ie&(a>=1)&(a<=4)&~moved&~made,a,0),precall_next,precall_used|precall_move,precall_move,third_used|actual_third,last_guided_cost,reuse_started|reuse_step,next_reuse_remaining),(rec,extra)
    return jax.lax.scan(step,carr,None,16)

CONFIG={name:(3,1,16,0,0,0,r,d) for name,r,d in [
    ("standard",0,0),("precheck",2,0),("stalled",2,3),("proactive",2,4),("movement",2,2),("pair",2,5),("hybrid",2,6),("rounded",2,11),("defer",2,12),("approach",2,13),("guard",2,14),("spawnline",2,16),("combined",2,17),("excavate",2,18),("excavate_only",2,19)]}
CONFIG.update(single_auto=(1,0,16,0,0,0,0,0),single_dig=(1,0,16,0,0,0,0,23),single_front=(1,0,16,0,0,0,0,24),single_pair=(1,0,16,0,0,0,0,30),pair_and_front=(1,0,16,0,0,0,0,31),pair_stock=(1,0,16,0,0,0,0,32),pair_threat=(1,0,16,0,0,0,0,33),pair_both=(1,0,16,0,0,0,0,34),pair_resample=(1,0,16,0,0,0,0,35),front_all=(1,0,16,0,0,0,0,36),pair_stock_all=(1,0,16,0,0,0,0,37),guard_same_craft=(1,0,16,0,0,0,0,38),table_site=(1,0,16,0,0,0,0,39),site_and_guard=(1,0,16,0,0,0,0,40),site_rock=(1,0,16,0,0,0,0,41),reverse_site=(1,0,16,0,0,0,0,42),clear_obstacle=(1,0,16,0,0,0,0,43))

CONFIG["clear_supply"]=(*CONFIG["clear_obstacle"],1)
CONFIG["clear_supply_reserved"]=(*CONFIG["clear_obstacle"],2)
CONFIG["clear_supply_reserved_joint"]=(*CONFIG["clear_obstacle"],4)
CONFIG["clear_supply_joint_topup"]=(*CONFIG["clear_obstacle"],5)
CONFIG["joint_visible"]=(1,1,16,0,0,0,0,43,4)
CONFIG["topup_visible"]=(1,1,16,0,0,0,0,43,5)
CONFIG["joint_resume_once"]=(1,3,16,0,0,0,0,43,4)
CONFIG["topup_resume_once"]=(1,3,16,0,0,0,0,43,5)
CONFIG["joint_rounded_health"]=(*CONFIG["joint_visible"],1)
CONFIG["joint_rounded_resume"]=(*CONFIG["joint_resume_once"],1)
CONFIG["station_local_dig"]=(*CONFIG["clear_supply_reserved_joint"],0,1)
CONFIG["station_route_now"]=(*CONFIG["clear_supply_reserved_joint"],0,2)
CONFIG["certified_joint_route"]=(*CONFIG["clear_supply_reserved_joint"],0,4)
CONFIG["danger_handoff"]=(*CONFIG["clear_supply_reserved_joint"],0,5)
CONFIG["rounded_with_route"]=(*CONFIG["joint_rounded_health"],4)
CONFIG["rounded_with_first_alignment"]=(*CONFIG["joint_rounded_health"],8)
CONFIG["second_pick_any"]=(*CONFIG["joint_rounded_health"],14)
CONFIG["second_pick_visible"]=(*CONFIG["joint_rounded_health"],15)
CONFIG["second_pick_access"]=(*CONFIG["joint_rounded_health"],16)
CONFIG["second_pick_access_craft"]=(*CONFIG["joint_rounded_health"],17)
CONFIG["second_pick_before_leaving"]=(*CONFIG["joint_rounded_health"],20)
CONFIG["second_pick_bounded_exit"]=(*CONFIG["joint_rounded_health"],21)
CONFIG["second_pick_recipe_expiry"]=(*CONFIG["joint_rounded_health"],22)
CONFIG["second_pick_repair_station"]=(*CONFIG["joint_rounded_health"],23)
CONFIG["second_pick_station_handoff"]=(*CONFIG["joint_rounded_health"],24)
CONFIG["second_sword_ready"]=(*CONFIG["joint_rounded_health"],27)
CONFIG["second_sword_access"]=(*CONFIG["joint_rounded_health"],28)
CONFIG["second_sword_vital_reserve"]=(*CONFIG["joint_rounded_health"],29)
CONFIG["dual_tool_shared_budget"]=(*CONFIG["joint_rounded_health"],32)
CONFIG["dual_tool_diamond_priority"]=(*CONFIG["joint_rounded_health"],33)
CONFIG["dual_tool_sword_without_route"]=(*CONFIG["joint_rounded_health"],36)
CONFIG["dual_tool_projectile_guard"]=(*CONFIG["joint_rounded_health"],38)
CONFIG["dual_tool_spawn_site_guard"]=(*CONFIG["joint_rounded_health"],39)
CONFIG["first_skill_cycle_handoff"]=(*CONFIG["joint_rounded_health"],40)
CONFIG["first_skill_cycle_resample"]=(*CONFIG["joint_rounded_health"],41)
CONFIG["first_skill_cycle_dig"]=(*CONFIG["joint_rounded_health"],43)
CONFIG["first_skill_cycle_station_route"]=(*CONFIG["joint_rounded_health"],44)
CONFIG["first_skill_live_replan"]=(*CONFIG["joint_rounded_health"],45)
CONFIG["first_skill_early_live_replan"]=(*CONFIG["joint_rounded_health"],46)
CONFIG["blocked_placement_resample"]=(*CONFIG["joint_rounded_health"],49)
CONFIG["blocked_placement_route"]=(*CONFIG["joint_rounded_health"],50)
CONFIG["blocked_placement_combined"]=(*CONFIG["joint_rounded_health"],51)
CONFIG["second_sword_with_blocked_placement_recovery"]=(*CONFIG["second_sword_access"],1)
policy_primary, _, *later_stages = CONFIG["second_sword_access"]
CONFIG["second_sword_access_no_diamond"]=(policy_primary,0,*later_stages)
CONFIG["second_sword_repair_no_diamond"]=(*CONFIG["second_sword_access_no_diamond"],1)
CONFIG["diamond_first_preserve_dig"]=(*CONFIG["second_sword_with_blocked_placement_recovery"],1)
CONFIG["diamond_first_matched_wait"]=(*CONFIG["second_sword_with_blocked_placement_recovery"],2)
CONFIG["diamond_keep_current_target"]=(*CONFIG["second_sword_with_blocked_placement_recovery"],0,1)
CONFIG["diamond_complete_sight_route"]=(*CONFIG["second_sword_with_blocked_placement_recovery"],0,2)
resume_primary, _, *resume_stages = CONFIG["second_sword_with_blocked_placement_recovery"]
CONFIG["second_sword_recovery_resume"]=(resume_primary,3,*resume_stages)
CONFIG["diamond_complete_sight_resume"]=(*CONFIG["second_sword_recovery_resume"],0,2)
CONFIG["diamond_then_direct_sword"]=(*CONFIG["diamond_complete_sight_resume"],1)
CONFIG["diamond_then_sword_setup"]=(*CONFIG["diamond_complete_sight_resume"],2)
CONFIG["second_ore_front"]=(*CONFIG["diamond_complete_sight_resume"],0,1)
CONFIG["second_ore_route"]=(*CONFIG["diamond_complete_sight_resume"],0,2)
CONFIG["second_wood_route"]=(*CONFIG["diamond_complete_sight_resume"],0,3)
CONFIG["second_iron_or_wood_route"]=(*CONFIG["diamond_complete_sight_resume"],0,4)
CONFIG["second_resource_facing_route"]=(*CONFIG["diamond_complete_sight_resume"],0,5)
CONFIG["second_resource_facing_tie"]=(*CONFIG["diamond_complete_sight_resume"],0,6)
CONFIG["second_tool_dry_one"]=(*CONFIG["second_resource_facing_tie"],1)
CONFIG["alignment_off"]=(*CONFIG["second_tool_dry_one"],1)
CONFIG["public_station_replan"]=(*CONFIG["second_tool_dry_one"],4)
CONFIG["public_station_progress"]=(*CONFIG["second_tool_dry_one"],5)
CONFIG["public_station_expanded_risk"]=(*CONFIG["second_tool_dry_one"],6)
CONFIG["public_station_visibility"]=(*CONFIG["second_tool_dry_one"],7)
CONFIG["public_station_geometry_trigger"]=(*CONFIG["second_tool_dry_one"],9)
CONFIG["public_station_excavate_route"]=(*CONFIG["second_tool_dry_one"],10)
CONFIG["public_station_table_seed"]=(*CONFIG["second_tool_dry_one"],11)
CONFIG["public_station_attack_once"]=(*CONFIG["second_tool_dry_one"],12)
CONFIG["public_station_attack_while_blocked"]=(*CONFIG["second_tool_dry_one"],13)
CONFIG["public_station_attack_followup"]=(*CONFIG["second_tool_dry_one"],14)
CONFIG["public_station_wood_bridge"]=(*CONFIG["second_tool_dry_one"],17)
CONFIG["public_station_wood_arrival_guard"]=(*CONFIG["second_tool_dry_one"],19)
CONFIG["public_station_wood_veto_end"]=(*CONFIG["second_tool_dry_one"],20)
CONFIG["public_station_wood_safe_activation"]=(*CONFIG["second_tool_dry_one"],22)
CONFIG["public_station_wood_tree_visibility"]=(*CONFIG["second_tool_dry_one"],28)
CONFIG["public_station_wood_reopen"]=(*CONFIG["second_tool_dry_one"],30)
CONFIG["public_station_wood_reopen_progress"]=(*CONFIG["second_tool_dry_one"],31)
CONFIG["public_station_wood_reopen_preserve_table"]=(*CONFIG["second_tool_dry_one"],33)
CONFIG["public_station_wood_reopen_progress_each_step"]=(*CONFIG["second_tool_dry_one"],60)
CONFIG["public_station_wood_reopen_expanded_risk"]=(*CONFIG["second_tool_dry_one"],61)
CONFIG["public_station_wood_reopen_tree_yield"]=(*CONFIG["second_tool_dry_one"],62)
CONFIG["public_station_wood_reopen_risk_tree_yield"]=(*CONFIG["second_tool_dry_one"],63)
CONFIG["public_station_wood_arrival_tree_yield"]=(*CONFIG["second_tool_dry_one"],64)
CONFIG["public_station_wood_arrival_repeat_safe"]=(*CONFIG["second_tool_dry_one"],65)
CONFIG["public_station_wood_arrival_repeat_danger"]=(*CONFIG["second_tool_dry_one"],66)
CONFIG["public_station_wood_stalled_mine"]=(*CONFIG["second_tool_dry_one"],67)
CONFIG["public_station_wood_stack_prefilter"]=(*CONFIG["second_tool_dry_one"],76)
CONFIG["public_station_wood_base_prefilter"]=(*CONFIG["second_tool_dry_one"],77)
CONFIG["public_station_wood_stalled_mine_attack"]=(*CONFIG["second_tool_dry_one"],68)
_diamond_base=CONFIG["public_station_wood_veto_end"]
assert _diamond_base[1]==3
CONFIG["second_resume_free"]=(_diamond_base[0],4,*_diamond_base[2:])
CONFIG["second_resume_progress"]=(_diamond_base[0],5,*_diamond_base[2:])
CONFIG["public_station_wood_full_certificate"]=(*CONFIG["second_tool_dry_one"],18)
CONFIG["alignment_defer_stone"]=(*CONFIG["second_tool_dry_one"],2)
CONFIG["second_tool_dry_three"]=(*CONFIG["second_resource_facing_tie"],3)
FIELDS="alive first end new de ie retry_window pick seen route close mine newpick sword reason count calls table furnace danger sleep hp food water energy wood stone coal iron changed idiff ddiff eligible front completed reward done pa action repair_now search moved made can_route can_build recover stall y x pair_start pair_exec pair_phase built_table built_furnace health_integer corrected_boundary deferred long_walk avoided_arrow excavate turn_to_stone stock_guard site_start site_finish rock_begin rock_dig rock_place reverse_start reverse_finish clear_start clear_finish supply_start supply_step supply_diff supply_tile supply_estimate supply_filled reserve_topup resumed health_gt health_decoded conflict_dig conflict_reuse station_route_cost yielded first_align alignment_changed iron_mined second_candidate second_visible second_craft second_changed second_success second_cost sword_before sword_after travel travel_changed travel_moved arrived travel_distance station_table station_furnace leaving window_open window_trigger window_left resource_trigger recipe_lost post_wood post_stone post_coal post_iron station_place station_built station_changed reverse_request reverse_craft reverse_changed reverse_success reverse_cost shared_left diamond_known suppressed_travel skip_projectile_site predicted_site_impact skip_spawn_site predicted_spawn_site repair_cycle loop_retry loop_handoff skill_before_loop loop0 loop1 loop2 repairing_wall dig_tile_pre dig_tile_post route_exec route_start route_cost_now route_cap post_table post_furnace early_station station_search repeated_place place_resample failed_place_code preserved_first sight_changed guide_continuing guide_was_used guide_count decoded_health face public_diamond iron_pick_inventory iron_sword_inventory diamond_inventory allows_iron_pick allows_iron_sword joint_ready post_diamond_craft post_diamond_setup ore_use ore_changed ore_success ore_count ore_cost wood_recovery wood_recovered ppo_resource_cost dry_action defer_alignment finish_query finish_override prefinish_action finish_action public_distance geometry_defer gate_distance route_dig table_seed enemy_yield target_hostile before_enemy_yield followup_attack wood_bridge reserve_distance bridge_guard defer_wood wood_retry wood_first_cost diamond_cost first_resume_cost extra_resumed tree_release repeat_route move_yield move_proposal known_stone wood_callback_live wood_omitted wood_probe table_tree_release cycle_certified_action furnace_ore_yield station_stone_yield support_candidate support_distance support_action can_keep support_override probed_action gate_candidate gate_actual gate_common gate_goal gate_known gate_finite need_wood need_stone need_coal need_iron visible_wood visible_table_count visible_furnace_count wooden_pick supply_candidate_a used_supply supply_left_a spent_supply supply_ok_a supply_estimate_a prospective_a certified_a supply_start_a safe_round_a precall_move precall_craft precall_distance precall_total precall_query precall_cap prior_precall_left prior_precall_used diamond_spend_before used_before running_before exhausted_resume eligible_for_resume query_guide resume_pending extra_pending route_fits allowed_guide first_resume_cost_debug actual_third third_pending_debug last_guided_cost_debug table_yield tree_clear empty_wood_attempt reserve_replaced empty_query_flag reserved_distance reserved_action reserve_budget hp_ledger_zombie hp_ledger_arrow hp_ledger_intrinsic hp_ledger_cap visible_coal".split()+[f"achnew{i}" for i in range(22)]+[f"mask{i}" for i in range(1,6)]+[f"risk{i}" for i in range(63)]+[f"grid{i}" for i in range(63)]+[f"mob{i}" for i in range(63)]+["table_reuse_step","table_reuse_cost","mineral_yield"]
def games(seed,world0,mode,trace_worlds=()):
    world=j.arange(world0,world0+B,dtype=j.int32)
    par=e.load(seed);sk=e.load_skill(seed+15000);ob,st=e.reset(world)
    z=j.zeros(B,j.int32); f=j.zeros(B,bool)
    c=(e.initial(ob,st),j.zeros((B,128)),f,z,z,z,f,f,z,z,j.zeros((B,6)),f,z,z,z,z,z,z,f,f,f,f,f,z,z,f,z,z,f,f,f,f,f,f,z,z,f,f,j.zeros((B,3),j.int32),f,z,z,z,f,f,f,f,z,f,f,f,f,f,f)
    c=(*c,f,f,j.full(B,999,j.int32),f,j.full(B,999,j.int32),f,z,z,z,f,f,f,j.full(B,999,j.int32),f,z)
    controls=CONFIG[mode]
    controls=controls+(0,)*(18-len(controls))
    data=[];tot=np.zeros((B,35))
    while np.any(c[0][3]):
        c,(r,x)=block(par,sk,world,c,*controls)
        data.append(np.asarray(x));tot+=np.asarray(r).sum(0,dtype=float)
        assert len(data)<=625
    x=np.concatenate(data)
    rows=[];events=[]
    for lane in range(B):
        length=int(tot[lane,0]);tr=dict(zip(FIELDS,x[:length,lane].T,strict=True))
        ix=lambda k:np.flatnonzero(tr[k])
        firsttime=lambda k:int(ix(k)[0]) if ix(k).size else -1
        row=dict(seed=seed,world=world0+lane,mode=mode,length=length,raw=tot[lane,1],iron_calls=len(ix("first")),
                 iron_steps=len(ix("ie")),iron_changed=len(ix("idiff")),completed=len(ix("completed")),diamond_steps=len(ix("de")),
                 diamond_changed=len(ix("ddiff")),retry_window=len(ix("retry_window")),seen_ticks=len(ix("seen")),
                 danger_seen=int((tr["seen"]*tr["danger"]).sum()),unsafe_seen=int((tr["seen"]*(1-tr["eligible"])).sum()))
        for k in ["newpick","pick","sword","seen","route","new","mine","front","close","retry_window"]:
            row[k+"_t"]=firsttime(k)
        for i in range(22):row["ach"+str(i)]=int(tot[lane,13+i])
        row.update(repairs=len(ix("repair_now")),search_steps=len(ix("search")),recovery_steps=len(ix("recover")))
        row.update(pair_starts=len(ix("pair_start")),pair_steps=len(ix("pair_exec")),pair_tables=len(ix("built_table")),pair_furnaces=len(ix("built_furnace")),boundary_ticks=len(ix("corrected_boundary")),deferred_ticks=len(ix("deferred")),first_t=firsttime("first"),long_walks=len(ix("long_walk")),avoids=len(ix("avoided_arrow")),cuts=len(ix("excavate")),stone_turns=len(ix("turn_to_stone")),guards=len(ix("stock_guard")),sites=len(ix("site_start")),site_placements=len(ix("site_finish")),rock_attempts=len(ix("rock_begin")),rock_digs=len(ix("rock_dig")),rock_placements=len(ix("rock_place")),reverse_starts=len(ix("reverse_start")),reverse_finishes=len(ix("reverse_finish")),clear_starts=len(ix("clear_start")),clear_finishes=len(ix("clear_finish")),supply_starts=len(ix("supply_start")),supply_steps=len(ix("supply_step")),supply_changed=len(ix("supply_diff")),topup_steps=len(ix("reserve_topup")),resumptions=len(ix("resumed")),conflict_digs=len(ix("conflict_dig")),conflict_routes=len(ix("conflict_reuse")),yielded_steps=len(ix("yielded")))
        row.update(first_align=firsttime("first_align"),alignment_changed=len(ix("alignment_changed")),iron_mined=firsttime("iron_mined"))
        row.update(second_candidate_t=firsttime("second_candidate"),second_visible_t=firsttime("second_visible"),second_t=firsttime("second_craft"),second_changed=len(ix("second_changed")),travel_steps=len(ix("travel")),travel_changed=len(ix("travel_changed")),arrived_t=firsttime("arrived"),window_steps=len(ix("window_open")))
        row.update(ore_steps=len(ix("ore_use")),ore_changed=len(ix("ore_changed")),ore_success=len(ix("ore_success")),wood_recovery_steps=len(ix("wood_recovery")),wood_success=len(ix("wood_recovered")),dry_actions=len(ix("dry_action")),dry_crafts=int((tr["dry_action"]*tr["reverse_success"]).sum()),alignment_deferred=len(ix("defer_alignment")))
        row.update(finish_query=len(ix("finish_query")),finish_override=len(ix("finish_override")),geometry_defers=len(ix("geometry_defer")),route_digs=len(ix("route_dig")),table_seed_actions=len(ix("table_seed")),enemy_yields=len(ix("enemy_yield")),followup_attacks=len(ix("followup_attack")),wood_bridge_steps=len(ix("wood_bridge")),wood_bridge_guards=len(ix("bridge_guard")),extra_resumes=len(ix("extra_resumed")),wood_activation_defers=len(ix("defer_wood")),wood_retry_steps=len(ix("wood_retry")),tree_release_steps=len(ix("tree_release")),repeat_route_steps=len(ix("repeat_route")),move_yield_steps=len(ix("move_yield")),
                   wood_probe_rows=len(ix("wood_probe")),wood_screenable_rows=len(ix("wood_omitted")),
                   wood_callback_ticks=len(ix("wood_callback_live")))
        public_trace=["action","pa","reward","done","x","y","hp","wood","stone","coal","iron","face",
                      "table","furnace","ie","de"]+[f"{k}{i}" for k in ("grid","mob") for i in range(63)]
        digest=hashlib.sha256()
        for field in public_trace:
            digest.update(np.asarray(tr[field],dtype="<f4").tobytes())
        digest.update(np.asarray(c[0][6][lane],dtype="<f4").tobytes())
        row["trace_sha256"]=digest.hexdigest()
        row.update(iron_yields=len(ix("table_yield")),tree_clears=len(ix("tree_clear")),third_resumes=len(ix("actual_third")))
        row["empty_wood_attempts"]=len(ix("empty_wood_attempt"))
        row["reserve_replaced"]=len(ix("reserve_replaced"))
        rows.append(row)
        if world0+lane in trace_worlds:
            wt=trace_worlds[world0+lane]
            for t in range(max(0,wt-4),length):
                events.append(dict(seed=seed,world=world0+lane,mode=mode,kind="tick",t=t,**{k:tr[k][t].item() for k in FIELDS}))
        for typ in ["first","end","ie","precall_move","precall_craft","table_reuse_step","pair_exec","deferred","long_walk","avoided_arrow","excavate","turn_to_stone","stock_guard","site_start","site_finish","rock_begin","rock_dig","rock_place","reverse_start","reverse_finish","clear_start","clear_finish","supply_start","supply_step","supply_filled","reserve_topup","de","resumed","conflict_dig","conflict_reuse","yielded","first_align","alignment_changed","iron_mined","second_craft","travel","arrived","window_open","station_place","reverse_craft","suppressed_travel","skip_projectile_site","repair_cycle","route_exec","station_search","preserved_first","sight_changed","post_diamond_craft","post_diamond_setup","ore_use","dry_action","defer_alignment","finish_query","finish_override","geometry_defer","route_dig","table_seed","enemy_yield","followup_attack","defer_wood","wood_bridge","tree_release","repeat_route","move_yield","station_stone_yield","support_override"]:
            for t in ix(typ):
                ev=dict(seed=seed,world=world0+lane,mode=mode,kind=typ,t=int(t),remaining=length-1-int(t))
                for k in ["calls","count","reason","table","furnace","danger","sleep","hp","food","water","energy","wood","stone","coal","iron","changed","pa","action","moved","made","supply_diff","supply_tile","supply_estimate","supply_filled","can_route","can_build","recover","stall","y","x","ddiff","eligible","route","mine","newpick","health_gt","health_decoded","station_route_cost","pair_start","pair_exec","pair_phase","built_table","built_furnace","health_integer","corrected_boundary","deferred","long_walk","avoided_arrow","excavate","turn_to_stone","stock_guard","site_start","site_finish","rock_begin","rock_dig","rock_place","reverse_start","reverse_finish","clear_start","clear_finish","supply_start","supply_step","supply_filled","reserve_topup","de","resumed","conflict_dig","conflict_reuse","yielded","first_align","alignment_changed","iron_mined","second_candidate","second_visible","second_craft","second_changed","second_success","second_cost","sword_before","sword_after","travel","travel_changed","travel_moved","arrived","travel_distance","station_table","station_furnace","leaving","window_open","window_trigger","window_left","resource_trigger","recipe_lost","post_wood","post_stone","post_coal","post_iron","station_place","station_built","station_changed","reverse_request","reverse_craft","reverse_changed","reverse_success","reverse_cost","shared_left","diamond_known","suppressed_travel","skip_projectile_site","predicted_site_impact","skip_spawn_site","predicted_spawn_site","repair_cycle","loop_retry","loop_handoff","skill_before_loop","loop0","loop1","loop2","repairing_wall","dig_tile_pre","dig_tile_post","route_exec","route_start","route_cost_now","route_cap","post_table","post_furnace","early_station","station_search","repeated_place","place_resample","failed_place_code","preserved_first","face","public_diamond","sight_changed","guide_count","diamond_inventory","allows_iron_sword","joint_ready","post_diamond_craft","post_diamond_setup","ore_use","ore_changed","ore_success","ore_count","ore_cost","wood_recovery","wood_recovered","ppo_resource_cost","dry_action","defer_alignment","iron_pick_inventory","iron_sword_inventory","finish_query","finish_override","prefinish_action","finish_action","public_distance","geometry_defer","gate_distance","route_dig","table_seed","enemy_yield","followup_attack","target_hostile","before_enemy_yield","wood_bridge","reserve_distance","bridge_guard","wood_retry","wood_first_cost","tree_release","repeat_route","move_yield","move_proposal","known_stone","precall_distance","precall_move","precall_craft","precall_total","gate_actual","gate_goal","table_reuse_cost"]:
                    ev[k]=float(tr[k][t])
                events.append(ev)
    return rows,events
def write(writer,fp,rows):
    if rows and writer is None:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader()
    if rows:writer.writerows(rows);fp.flush()
    return writer

def main():
    global ROOTS
    phase=sys.argv[1]
    if phase=="smoke":
        ROOTS=(714101,714102,714103)
        rows,_=games(138101,88400000,"standard")
        with (OUT.parent/"diamond_reentry_20261124/episodes_138101.csv").open() as f:
            old=[r for r in csv.DictReader(f) if r["mode"]=="retry_visible"][:B]
        for r,b in zip(rows,old,strict=True):
            for k in ["world","length","raw","iron_calls",*[f"ach{i}" for i in range(22)]]:assert abs(r[k]-float(b[k]))<1e-6
        print("PASS",len(rows));return
    if phase=="counterfactual":
        for seed in map(int,sys.argv[2:]):
            for panel,root in [("dev",736101),("check",737101)]:
                source=OUT.parent/"iron_skill_minimal_intervention_20261124"
                with (source/f"events_{panel}_{seed}.csv").open() as f:
                    affected={int(r["world"]) for r in csv.DictReader(f) if r["mode"]=="precheck" and r["kind"]=="end" and r["calls"]=="1.0" and r["reason"]=="3.0"}
                if not affected:continue
                first={"dev":90800000,"check":90900000}[panel]
                ROOTS=(root,root+1,root+2)
                block.clear_cache()
                with (OUT/f"branch_{panel}_{seed}.csv").open("x",newline="") as f:
                    writer=None
                    for offset in (0,32):
                        if not any(first+offset<=w<first+offset+32 for w in affected):continue
                        for mode in ("precheck","proactive","pair","hybrid"):
                            rows,events=games(seed,first+offset,mode)
                            ends={r["world"]:r for r in events if r["kind"]=="end" and r["calls"]==1}
                            for r in rows:
                                if r["world"] not in affected:continue
                                r["first_end"]=int(ends[r["world"]]["reason"])
                                r["first_call_steps"]=int(ends[r["world"]]["count"])
                            writer=write(writer,f,[r for r in rows if r["world"] in affected])
        return
    modes=["clear_supply_reserved_joint","clear_supply_joint_topup","joint_visible","topup_visible"];n=128
    first,root={"dev":(111100000,909101),"check":(104300000,849101)}[phase]
    ROOTS=(root,root+1,root+2)
    for seed in map(int,sys.argv[2:]):
        with (OUT/f"{phase}_{seed}.csv").open("x",newline="") as f,(OUT/f"events_{phase}_{seed}.csv").open("x",newline="") as ef:
            writer=ew=None
            for off in range(0,n,B):
                for mode in modes:
                    rs,ev=games(seed,first+off,mode)
                    writer=write(writer,f,rs);ew=write(ew,ef,ev)
                print(seed,off+B,flush=True)
if __name__=="__main__":main()
















