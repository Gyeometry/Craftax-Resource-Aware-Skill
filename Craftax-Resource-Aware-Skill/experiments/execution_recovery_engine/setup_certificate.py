"""Plan an approach that leaves a public, budgeted station setup route."""
from collections import deque

from public_route import ADJACENCY, CENTER, OPEN, VICINITY, in_frame, shortest
from wood_bridge import recenter


def find_checked(board, occupancy, unsafe, mask, wood, stone, budget):
    """Return approach moves, first movement and total moves including craft."""
    stations = tuple(k for k, value in enumerate(board) if value in (11, 12))
    if not stations or budget < 2:
        return 0, 0, 0
    visible = [frozenset(k for k in stations if in_frame(k,pos)) for pos in range(63)]
    root = CENTER, -1, frozenset(stations)
    queue = deque([(root,0,0)])
    visited = {root}
    best_total = budget + 1
    best = (0,0,0)
    while queue:
        (pos,face,tracked), moves, action = queue.popleft()
        if moves+1 >= best_total:
            continue
        near = VICINITY[pos]
        table = any(board[k]==11 for k in near & tracked)
        furnace = any(board[k]==12 for k in near & tracked)
        # Missing facilities are evaluated only using the current public grid.
        known = len(near)==8 and all(board[k]!=0 and (k not in stations or k in tracked) for k in near)
        valid_gate = known and wood >= (1 if table else 3) and stone >= (1 if furnace else 2)
        if moves and valid_gate:
            if table and furnace:
                return moves,action,moves+1
            room = min(budget,best_total-1) - moves - 1
            if room > 0:
                board_now = [0 if k in stations and k not in tracked else v for k,v in enumerate(board)]
                length,_ = shortest(recenter(board_now,pos,0),recenter(occupancy,pos,True),
                                    recenter(unsafe,pos,True),wood,stone,face+1,
                                    [True]*17,room,0,retain=True)
                if length:
                    best_total = moves+length+1
                    best = moves,action,best_total
            # The unchanged AUTO enters at the first valid gate, so stop here.
            continue
        if moves+2>=best_total:
            continue
        for direction,dest in enumerate(ADJACENCY[pos]):
            if (dest<0 or board[dest] not in OPEN or occupancy[dest] or unsafe[dest]
                    or (moves==0 and not mask[direction+1])):
                continue
            child = dest,direction,tracked & visible[dest]
            if child[-1] and child not in visited:
                visited.add(child)
                queue.append((child,moves+1,action or (direction+1)))
    return best
