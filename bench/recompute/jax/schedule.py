# Prints the scheduled ENTRY computation of an XLA text dump with the size of
# each result, its operands, and the memory live at each instruction.
# Usage: python schedule.py DUMP.txt [MIN_MIB [HOIST]]
# Results smaller than MIN_MIB (default 1) are left out of the listing, though
# they still count towards the totals. Parameters and the root are not counted.
# HOIST is a regular expression. Each instruction it matches is moved, with
# the instructions only it reads, to just after the last of its other
# operands, and the listing shows the order that gives.
import re
import sys

path = sys.argv[1]
least = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
hoist = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None

sizes = {"f32": 4, "s32": 4, "u32": 4, "f64": 8, "s64": 8, "u64": 8, "pred": 1, "u8": 1, "s8": 1, "f16": 2}
lines = open(path).read().split("\n")
start = next(i for i, line in enumerate(lines) if line.startswith("ENTRY"))
entry = []
for line in lines[start + 1:]:
    if line.startswith("}"):
        break
    entry.append(line)

define = re.compile(r"^\s*(ROOT )?%?([\w.\-]+) = (\(.*?\)|\S+) ([\w\-]+)\((.*)$")
shape = re.compile(r"(\w+)\[([\d,]*)\]")
order, size, reads, kind = [], {}, {}, {}
for line in entry:
    match = define.match(line)
    if not match:
        continue
    root, name, result, opcode, rest = match.groups()
    total = 0
    for dtype, dims in shape.findall(result):
        count = 1
        for dim in filter(None, dims.split(",")):
            count *= int(dim)
        total += count * sizes.get(dtype, 4)
    order.append(name)
    kind[name] = "root" if root else opcode
    size[name] = 0 if opcode in ("parameter", "bitcast", "get-tuple-element") or root else total
    reads[name] = [operand for operand in re.findall(r"%([\w.\-]+)", rest.split("), ")[0]) if operand != name]

if hoist:
    readers = {name: [other for other in order if name in reads[other]] for name in order}
    for target in [name for name in order if hoist.search(name)]:
        group = [target]
        for name in group:
            for operand in reads[name]:
                if operand in size and kind[operand] != "parameter" and all(reader in group for reader in readers[operand]):
                    group.append(operand)
        outside = [operand for name in group for operand in reads[name] if operand in size and operand not in group]
        rest = [name for name in order if name not in group]
        after = max((rest.index(operand) for operand in outside), default=-1)
        order = rest[: after + 1] + [name for name in order if name in group] + rest[after + 1:]
    for index, name in enumerate(order):
        assert all(order.index(operand) < index for operand in reads[name] if operand in size), name

# A bitcast or a tuple element shares its operand's buffer, so a read of one
# is a read of what it was made from.
source = {}
for name in order:
    if kind[name] in ("bitcast", "get-tuple-element") and reads[name]:
        source[name] = source.get(reads[name][0], reads[name][0])
operands = {name: [source.get(operand, operand) for operand in reads[name]] for name in order}

position = {name: index for index, name in enumerate(order)}
last = {name: position[name] for name in order}
for name in order:
    for operand in operands[name]:
        if operand in position:
            last[operand] = max(last[operand], position[name])
# What the root reads stays live to the end.
for name in order:
    if kind[name] == "root":
        for operand in operands[name]:
            if operand in last:
                last[operand] = len(order)

peak, peak_at = 0, None
for index, name in enumerate(order):
    live = sum(size[other] for other in order[: index + 1] if last[other] >= index)
    if live > peak:
        peak, peak_at = live, name
    if size[name] / 2**20 >= least:
        shown = [operand for operand in operands[name] if size.get(operand, 0) / 2**20 >= least]
        print(f"{index:4d} {live / 2**20:6.0f} MiB live  {name} ({size[name] / 2**20:.0f} MiB, last read at {last[name]}) <- {', '.join(shown)}")
print(f"peak {peak / 2**20:.0f} MiB at {peak_at}")
