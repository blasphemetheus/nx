# Usage: python sched_ilp.py PROBLEM [SECONDS]
#
# Solves the scheduling problem written by replay.exs (REPLAY_EXPORT=FILE) as
# an integer program: one instruction per step, every instruction after what
# it needs, minimizing the most bytes alive at any step.
#
# Variables: x[i, t] is 1 when instruction i runs at step t, alive[v, t] is 1
# when value v holds memory during step t, and peak bounds the bytes alive.
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

path = sys.argv[1]
limit = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0

size, kept, after, readers = {}, {}, [], {}
for line in open(path):
    kind, *rest = line.split()
    numbers = [int(part) for part in rest]
    if kind == "node":
        size[numbers[0]], kept[numbers[0]] = numbers[1], numbers[2]
    elif kind == "after":
        after.append((numbers[0], numbers[1]))
    elif kind == "read":
        readers.setdefault(numbers[1], set()).add(numbers[0])

count = len(size)
x = lambda i, t: i * count + t
alive = lambda v, t: count * count + v * count + t
peak = 2 * count * count
rows, lower, upper = [], [], []


def add(entries, low, high):
    rows.append(entries)
    lower.append(low)
    upper.append(high)


for i in range(count):
    add({x(i, t): 1 for t in range(count)}, 1, 1)
for t in range(count):
    add({x(i, t): 1 for i in range(count)}, 1, 1)
for i, j in after:
    entries = {x(i, t): t for t in range(count)}
    for t in range(count):
        entries[x(j, t)] = entries.get(x(j, t), 0) - t
    add(entries, 1, np.inf)
for v in range(count):
    for t in range(count):
        created = {x(v, s): 1 for s in range(t + 1)}
        if kept[v] or not readers.get(v):
            # Kept values stay alive; a value nobody reads is alive only
            # during its own step.
            entries = dict(created) if kept[v] else {x(v, t): 1}
            entries[alive(v, t)] = -1
            add(entries, -np.inf, 0)
        for reader in readers.get(v, ()):
            # Alive during step t when created by then and some reader has
            # not run before t.
            entries = dict(created)
            for s in range(t):
                entries[x(reader, s)] = entries.get(x(reader, s), 0) - 1
            entries[alive(v, t)] = -1
            add(entries, -np.inf, 0)
for t in range(count):
    entries = {alive(v, t): size[v] / 2**20 for v in range(count)}
    entries[peak] = -1
    add(entries, -np.inf, 0)

matrix = lil_matrix((len(rows), peak + 1))
for row, entries in enumerate(rows):
    for column, value in entries.items():
        matrix[row, column] = value

cost = np.zeros(peak + 1)
cost[peak] = 1
integrality = np.concatenate([np.ones(count * count), np.zeros(count * count + 1)])
bounds = Bounds(np.zeros(peak + 1), np.concatenate([np.ones(2 * count * count), [np.inf]]))
result = milp(cost, constraints=LinearConstraint(matrix.tocsr(), lower, upper), integrality=integrality, bounds=bounds, options={"time_limit": limit})
status = {0: "optimal", 1: "time limit", 2: "infeasible"}.get(result.status, str(result.status))
found = f"{result.fun:.2f} MiB" if result.x is not None else "no order found"
bound = getattr(result, "mip_dual_bound", None)
print(f"{path}: {count} instructions, {status}, {found}, lower bound {bound if bound is None else round(bound, 2)}", flush=True)
