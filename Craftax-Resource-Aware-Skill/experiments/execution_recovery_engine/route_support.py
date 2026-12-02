"""Return a full public route and whether the current first action can start one."""
import numpy as np

from excavation_route import shortest_with_dig
from public_route import shortest

ACTIONS=(1,2,3,4,5,8,9)


def check(grid,occupied,danger,wood,stone,face,mask,budget,preferred,allow_dig):
    cost,action=shortest(grid,occupied,danger,wood,stone,face,mask,budget,preferred)
    if cost==0 and allow_dig:
        cost,action=shortest_with_dig(grid,occupied,danger,wood,stone,face,mask,budget,preferred)
    return cost,action


def batch(query,grid,occupied,danger,inventory,face,mask,remaining,current,allow_dig):
    costs=np.zeros(len(query),dtype=np.int32)
    actions=np.zeros_like(costs)
    insertable=np.zeros(len(query),dtype=np.bool_)
    for i in np.flatnonzero(query):
        proposed=int(current[i])
        assert proposed in ACTIONS
        arrays=([int(v) for v in grid[i].reshape(-1)],
                [bool(v) for v in occupied[i].reshape(-1)],
                [bool(v) for v in danger[i].reshape(-1)])
        stock=int(inventory[i,0]),int(inventory[i,1])
        facing, budget = int(face[i]),int(remaining[i])
        allowed=mask[i]
        dig=bool(allow_dig[i])
        cost,first=check(*arrays,*stock,facing,allowed,budget,proposed,dig)
        costs[i],actions[i]=cost,first
        if cost and first==proposed:
            insertable[i]=True
        elif cost and bool(allowed[proposed]):
            restricted=np.zeros_like(allowed,dtype=np.bool_)
            restricted[proposed]=True
            retained,_=check(*arrays,*stock,facing,restricted,budget,proposed,dig)
            insertable[i]=retained>0
    return costs,actions,insertable

