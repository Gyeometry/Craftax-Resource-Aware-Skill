"""Bounded public-view search over movement, facing, and irreversible installations."""
from collections import deque
import numpy as np

STEPS = ((0,-1),(0,1),(-1,0),(1,0))
CLOSE = tuple((dy,dx) for dy in range(-1,2) for dx in range(-1,2) if (dy,dx)!=(0,0))
OPEN = {2,6,7,13}
SOLID = {3,4,5,8,9,10,11,12,15,16}
CENTER = 31

def offset(index,dy,dx):
    y,x=divmod(index,9)
    y,x=y+dy,x+dx
    return y*9+x if 0<=y<7 and 0<=x<9 else -1

ADJACENCY = tuple(tuple(offset(i,dy,dx) for dy,dx in STEPS) for i in range(63))
VICINITY = tuple(frozenset(offset(i,dy,dx) for dy,dx in CLOSE)-{-1} for i in range(63))

def in_frame(tile,position):
    ty,tx=divmod(tile,9)
    py,px=divmod(position,9)
    return abs(ty-py)<=3 and abs(tx-px)<=4

def shortest(board,mobs,threat,wood,stone,face,mask,budget,prefer,retain=False):
    table={i for i,v in enumerate(board) if v==11}
    furnace={i for i,v in enumerate(board) if v==12}
    if (wood<3 and not table) or (stone<2 and not furnace):
        return 0,0
    tracked=tuple(sorted(table|furnace))
    full_visibility=(1<<len(tracked))-1
    retained_masks=tuple(sum(1<<i for i,t in enumerate(tracked) if in_frame(t,pos))
                         for pos in range(63)) if retain else ()
    initial=(CENTER,face-1,-1,-1,full_visibility,True,True)
    pending=deque([(initial,0,0)])
    seen={initial}
    while pending:
        (pos,aim,placed_table,placed_furnace,visible,table_retained,furnace_retained),depth,first=pending.popleft()
        near=VICINITY[pos]
        if retain:
            known={t for i,t in enumerate(tracked) if visible & (1<<i)}
            can_table=table & near & known or table_retained and placed_table in near
            can_furnace=furnace & near & known or furnace_retained and placed_furnace in near
        else:
            can_table=table & near or placed_table in near
            can_furnace=furnace & near or placed_furnace in near
        if can_table and can_furnace:
            return depth,first
        if depth>=budget:
            continue
        choices=[]
        placed=(placed_table,placed_furnace)
        for direction,other in enumerate(ADJACENCY[pos]):
            if other<0:
                continue
            # The engine updates direction even if a known solid tile blocks a move.
            if board[other] in SOLID or other in placed:
                if direction!=aim:
                    choices.append((direction+1,(pos,direction,*placed)))
            elif board[other] in OPEN and not mobs[other] and not threat[other]:
                choices.append((direction+1,(other,direction,*placed)))
        front=ADJACENCY[pos][aim]
        if front>=0 and board[front] in OPEN and front not in placed and not mobs[front] and not threat[front]:
            if placed_table<0 and wood>=3:
                choices.append((8,(pos,aim,front,placed_furnace)))
            if placed_furnace<0 and stone>=2:
                choices.append((9,(pos,aim,placed_table,front)))
        if depth==0:
            choices=sorted((pair for pair in choices if mask[pair[0]]),key=lambda pair:pair[0]!=prefer)
        for action,choice in choices:
            next_pos,_,next_table,next_furnace=choice
            if retain:
                accessible=visible & retained_masks[next_pos]
                keep_table=table_retained and (next_table<0 or in_frame(next_table,next_pos))
                keep_furnace=furnace_retained and (next_furnace<0 or in_frame(next_furnace,next_pos))
                state=(*choice,accessible,keep_table,keep_furnace)
            else:
                state=(*choice,visible,True,True)
            if state not in seen:
                seen.add(state)
                pending.append((state,depth+1,first or action))
    return 0,0

def plan_batch(query,grid,occupied,danger,inventory,face,mask,remaining,proposed,retain):
    distances=np.zeros(len(query),np.int32)
    actions=np.zeros(len(query),np.int32)
    for i in np.flatnonzero(query):
        distances[i],actions[i]=shortest(
            grid[i].reshape(-1).tolist(),occupied[i].reshape(-1),danger[i].reshape(-1),
            int(inventory[i,0]),int(inventory[i,1]),int(face[i]),mask[i],int(remaining[i]),int(proposed[i]),bool(retain))
    return distances,actions
