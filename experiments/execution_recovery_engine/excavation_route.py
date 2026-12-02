"""Fallback joint-access planning with at most one publicly observed stone removal."""
from collections import deque

from public_route import ADJACENCY, VICINITY, OPEN, SOLID, CENTER, plan_batch

def shortest_with_dig(board, occupied, threat, wood, stone, face, mask, budget, preferred):
    table={i for i,v in enumerate(board) if v==11}
    furnace={i for i,v in enumerate(board) if v==12}
    if (wood<3 and not table) or (stone<1 and not furnace):
        return 0,0

    initial=(CENTER,face-1,-1,-1,-1)
    pending=deque([(initial,0,0)])
    visited={initial}
    while pending:
        (pos,aim,new_table,new_furnace,cleared),depth,first=pending.popleft()
        nearby=VICINITY[pos]
        if (table & nearby or new_table in nearby) and (furnace & nearby or new_furnace in nearby):
            return depth,first
        if depth>=budget:
            continue
        placed=(new_table,new_furnace)
        choices=[]
        for direction,other in enumerate(ADJACENCY[pos]):
            if other<0:
                continue
            opened=board[other] in OPEN or other==cleared
            if other in placed or board[other] in SOLID and not opened:
                if direction!=aim:
                    choices.append((direction+1,(pos,direction,*placed,cleared)))
            elif opened and not occupied[other] and not threat[other]:
                choices.append((direction+1,(other,direction,*placed,cleared)))
        front=ADJACENCY[pos][aim]
        if front>=0 and front not in placed and not occupied[front] and not threat[front]:
            if board[front] in OPEN or front==cleared:
                if new_table<0 and wood>=3:
                    choices.append((8,(pos,aim,front,new_furnace,cleared)))
                if new_furnace<0 and stone+(cleared>=0)>=2:
                    choices.append((9,(pos,aim,new_table,front,cleared)))
            elif board[front]==4 and cleared<0:
                choices.append((5,(pos,aim,*placed,front)))
        if depth==0:
            choices=sorted((choice for choice in choices if mask[choice[0]]),
                           key=lambda choice:choice[0]!=preferred)
        for action,state in choices:
            if state not in visited:
                visited.add(state)
                pending.append((state,depth+1,first or action))
    return 0,0

def plan_excavation_batch(query,grid,occupied,threat,inventory,face,mask,remaining,proposed,retain,can_dig):
    distances,actions=plan_batch(query,grid,occupied,threat,inventory,face,mask,remaining,proposed,retain)
    for i in (query & can_dig & (distances==0)).nonzero()[0]:
        distances[i],actions[i]=shortest_with_dig(grid[i].reshape(-1).tolist(),occupied[i].reshape(-1),
            threat[i].reshape(-1),int(inventory[i,0]),int(inventory[i,1]),int(face[i]),mask[i],
            int(remaining[i]),int(proposed[i]))
    return distances,actions
