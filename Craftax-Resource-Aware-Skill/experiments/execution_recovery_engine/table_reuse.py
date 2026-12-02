from collections import deque

from public_route import ADJACENCY, CENTER, OPEN, SOLID, shortest, VICINITY, in_frame
from wood_bridge import recenter


def certify(board, occupied, unsafe, stone, face, allowed, budget, place_first, wood_after=None, retain_table=False, retain_tree=False):
    if budget<2+int(place_first) or not 1<=face<=4:
        return None
    initial_cost=int(place_first)
    if place_first:
        front=ADJACENCY[CENTER][face-1]
        if not allowed[8] or board[front] not in OPEN or occupied[front] or unsafe[front]:
            return None
        board=list(board)
        board[front]=11
    anchors=[k for k in range(63) if board[k]==11]
    if retain_table and not anchors:
        return None
    tree_bits={k:1<<i for i,k in enumerate(j for j,tile in enumerate(board) if tile==5)}
    all_trees=(1<<len(tree_bits))-1
    if not all_trees:
        return None
    view=tuple(sum(bit for k,bit in tree_bits.items() if in_frame(k,pos)) for pos in range(63)) if retain_tree else ()
    root=CENTER,face-1,all_trees
    queue=deque([(root,initial_cost)])
    visited={root}
    best=budget+1
    while queue:
        (pos,aim,tracked),depth=queue.popleft()
        if depth+2>=best:
            continue
        front=ADJACENCY[pos][aim]
        initial_mask=allowed if depth==0 else (True,)*17
        if (front>=0 and tracked&tree_bits.get(front,0) and not occupied[front]
                and not unsafe[front] and initial_mask[5]):
            harvested=list(board)
            harvested[front]=7
            wood=wood_after if wood_after is not None else (1 if place_first else 3)
            moves_left=min(best-1,budget)-depth-2
            if moves_left>=0:
                local=recenter(harvested,pos,0)
                occ=recenter(occupied,pos,True)
                risk=recenter(unsafe,pos,True)
                setup,first=shortest(local,occ,risk,wood,stone,aim+1,(True,)*17,moves_left,0,retain=True)
                # The station solver returns (0,0) for either ready or unreachable.
                local_near={local[k] for k in (21,22,23,30,32,39,40,41)}
                if first or (11 in local_near and 12 in local_near):
                    best=min(best,depth+setup+2)
        if depth+3>=best:
            continue
        for direction,target in enumerate(ADJACENCY[pos]):
            if target<0 or not initial_mask[direction+1] or occupied[target]:
                continue
            if board[target] in OPEN and not unsafe[target]:
                child=target,direction
            elif board[target] in SOLID and direction!=aim:
                child=pos,direction
            else:
                continue
            if retain_table and not any(in_frame(k,child[0]) for k in anchors):
                continue
            remaining_trees=(tracked&view[child[0]]) if retain_tree else all_trees
            if not remaining_trees:
                continue
            child=(*child,remaining_trees)
            if child not in visited:
                visited.add(child)
                queue.append((child,depth+1))
    return best if best<=budget else None







def first_action_certificate(board, occupied, unsafe, stone, face, allowed, budget, retain_tree=False):
    costs = {}
    for action in range(1,6):
        if allowed[action]:
            mask=[i==action for i in range(17)]
            c=certify(board,occupied,unsafe,stone,face,mask,budget,False,wood_after=1,retain_table=True,retain_tree=retain_tree)
            if c is not None:
                costs[action]=c
    return costs


def reuse_batch(query,grid,occupied,risk,inv,face,mask,budget,prefer,retain_tree=False):
    import numpy as np

    query,grid,occupied,risk,inv,face,mask,budget,prefer=map(
        np.asarray,(query,grid,occupied,risk,inv,face,mask,budget,prefer))
    retain_tree=bool(np.asarray(retain_tree))
    distances=np.zeros(len(query),dtype=np.int32)
    actions=np.zeros(len(query),dtype=np.int32)
    for i in np.flatnonzero(query):
        board=grid[i].ravel().tolist()
        crowd=occupied[i].ravel().tolist()
        danger=risk[i].ravel().tolist()
        wood,stone=map(int,inv[i,:2])
        facing,cap,wanted=int(face[i]),int(budget[i]),int(prefer[i])
        if wood==0:
            costs=first_action_certificate(board,crowd,danger,stone,facing,mask[i].tolist(),cap,retain_tree)
            if costs:
                command=min(costs,key=lambda a:(costs[a],a!=wanted,a))
                distances[i],actions[i]=costs[command],command
        elif 11 in board and cap>=2:
            path,command=shortest(board,crowd,danger,wood,stone,facing,mask[i].tolist(),cap-1,wanted,retain=True)
            if path>0 and command>0:
                distances[i],actions[i]=path+1,command
    return distances,actions
