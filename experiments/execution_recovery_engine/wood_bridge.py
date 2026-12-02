"""Bounded public route to supply wood and optionally reserve completion cost."""
from collections import deque
from public_route import ADJACENCY, OPEN, SOLID, CENTER, shortest
import numpy as np

def recenter(field,pos,missing):
    y,x=divmod(pos,9)
    return [field[yy*9+xx] if 0<=yy<7 and 0<=xx<9 else missing
            for yy in range(y-3,y+4) for xx in range(x-4,x+5)]

def fill(board,occ,threat,inventory,face,mask,budget,need_finish,retain_targets=False,allow_empty=False,preferred=0,explain=False):
    wood,stone=int(inventory[0]),int(inventory[1])
    deficit=3-wood
    if deficit not in ((1,2,3) if allow_empty else (1,2)) or budget<deficit+3 or board.count(5)<deficit:
        return (0,0,0) if explain else (0,0)
    targets=tuple(i for i,tile in enumerate(board) if tile==5)
    target_bits={tile:1<<i for i,tile in enumerate(targets)}
    all_targets=(1<<len(targets))-1
    def visible_from(pos):
        y,x=divmod(pos,9)
        return sum(target_bits[t] for t in targets if abs(y-t//9)<=3 and abs(x-t%9)<=4)
    visible=[visible_from(i) for i in range(63)] if retain_targets else None
    s=(CENTER,face-1,(),all_targets)
    q=deque([(s,0,0)]); seen={s}
    while q:
        (pos,d,mined,tracked),depth,first=q.popleft()
        if len(mined)==deficit:
            executable=True
            length=0
            if need_finish:
                provisional=board.copy()
                for k in mined: provisional[k]=7
                b=recenter(provisional,pos,0)
                o=recenter(occ,pos,True)
                risk=recenter(threat,pos,True)
                length,_=shortest(b,o,risk,3,stone,d+1,[True]*17,budget-depth,0)
                executable=length>0 and depth+length<=budget
            if executable:return (depth,first,length) if explain else (depth,first)
        if depth>=budget-3:continue
        front=ADJACENCY[pos][d]
        known_safe=front>=0 and board[front]==5 and front not in mined and not occ[front] and not threat[front]
        still_tracked=bool(tracked&target_bits.get(front,0))
        choices=[(5,(pos,d,tuple(sorted((*mined,front)))))] if known_safe and still_tracked and len(mined)<deficit else []
        for i,target in enumerate(ADJACENCY[pos]):
            if target<0:continue
            if (board[target] in OPEN or target in mined) and not occ[target] and not threat[target]:
                choices.append((i+1,(target,i,mined)))
            elif board[target] in SOLID and target not in mined and d!=i and not occ[target]:
                choices.append((i+1,(pos,i,mined)))
        if depth==0 and preferred:
            choices.sort(key=lambda option:option[0]!=preferred)
        for action,state in choices:
            ongoing=tracked & visible[state[0]] if retain_targets else all_targets
            collected=set(state[2])
            available=sum(t not in collected and bool(ongoing&target_bits[t]) for t in targets)
            if len(collected)+available<deficit:
                continue
            state=(*state,ongoing)
            if state not in seen and (depth or mask[action]):
                seen.add(state);q.append((state,depth+1,first or action))
    return (0,0,0) if explain else (0,0)

def reserve_batch(query,grid,occupied,danger,inventory,face,mask,budget,need_finish,retain_targets,allow_empty=False,preferred=0):
    distances=np.zeros(len(query),np.int32)
    actions=np.zeros(len(query),np.int32)
    retention=np.broadcast_to(retain_targets,query.shape)
    finish=np.broadcast_to(need_finish,query.shape)
    empty=np.broadcast_to(allow_empty,query.shape)
    preferred=np.broadcast_to(preferred,query.shape)
    for i in np.flatnonzero(query):
        distances[i],actions[i]=fill(grid[i].ravel().tolist(),occupied[i].ravel(),danger[i].ravel(),
            inventory[i],int(face[i]),mask[i],int(budget[i]),bool(finish[i]),bool(retention[i]),bool(empty[i]),int(preferred[i]))
    return distances,actions
