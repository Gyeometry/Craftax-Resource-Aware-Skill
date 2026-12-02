"""Find a publicly reachable position that permits the original iron gate."""
from collections import deque

from public_route import ADJACENCY, CENTER, OPEN, VICINITY, in_frame


def find(board, occupied, risk, mask, wood, stone, budget):
    stations = tuple(i for i, tile in enumerate(board) if tile in (11, 12))
    if not stations or budget < 1:
        return 0, 0, False, False
    keep = [frozenset(k for k in stations if in_frame(k, pos)) for pos in range(63)]
    initial = CENTER, frozenset(stations)
    queue = deque([(initial, 0, 0)])
    explored = {initial}
    while queue:
        (pos, tracked), distance, first = queue.popleft()
        nearby = VICINITY[pos]
        table = any(board[k] == 11 for k in nearby & tracked)
        furnace = any(board[k] == 12 for k in nearby & tracked)
        enough = wood >= (1 if table else 3) and stone >= (1 if furnace else 2)
        known = len(nearby) == 8 and all(board[k] != 0 for k in nearby)
        if enough and known:
            return distance, first, table, furnace
        if distance == budget:
            continue
        for act, destination in enumerate(ADJACENCY[pos], 1):
            if (destination < 0 or board[destination] not in OPEN or occupied[destination]
                    or risk[destination] or (distance == 0 and not mask[act])):
                continue
            state = destination, tracked & keep[destination]
            if state[1] and state not in explored:
                explored.add(state)
                queue.append((state, distance + 1, first or act))
    return 0, 0, False, False


def batch(query, grid, occupied, risk, mask, inventory, cap, checked):
    import numpy as np
    lengths = np.zeros(len(query),np.int32)
    actions = np.zeros(len(query),np.int32)
    totals = np.zeros(len(query),np.int32)
    if checked:
        from setup_certificate import find_checked
    for i in np.flatnonzero(query):
        board = grid[i].ravel().tolist()
        blocked = occupied[i].ravel()
        danger = risk[i].ravel()
        args = (board,blocked,danger,mask[i],int(inventory[i,0]),int(inventory[i,1]))
        if checked:
            lengths[i],actions[i],totals[i] = find_checked(*args,int(cap[i])+1)
            assert totals[i] == 0 or lengths[i] < totals[i] <= int(cap[i])+1
        else:
            lengths[i],actions[i],_,_ = find(*args,int(cap[i]))
    return lengths,actions,totals
