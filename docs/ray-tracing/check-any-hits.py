#!/usr/bin/env python3
"""Count the return instructions of every `*AnyHit` visible function in a directory of metallibs.

usage: check-any-hits.py DIR   (each file a metallib; needs llvm-dis on PATH)

Prints one line per distinct set of `ret` instructions with the number of functions that have it.
For Control's 36 any-hit functions the whole output is one line,
`36 ('ret { i1, i1 } { i1 true, i1 true }',)`: every one accepts every candidate and continues,
which means the same under either order of the `{i1, i1}` pair.
"""
import collections, os, struct, subprocess, sys

MAGIC = b"\xde\xc0\x17\x0b"
counts = collections.Counter()
for name in sorted(os.listdir(sys.argv[1])):
    data = open(os.path.join(sys.argv[1], name), "rb").read()
    at = 0
    while (at := data.find(MAGIC, at)) >= 0:
        _, _, off, size, _ = struct.unpack_from("<5I", data, at)
        bitcode = data[at + off : at + off + size]
        at += 4
        text = subprocess.run(["llvm-dis", "-", "-o", "-"], input=bitcode, capture_output=True).stdout.decode()
        lines = text.splitlines()
        if len(lines) < 2 or "AnyHit" not in lines[1]:
            continue
        counts[tuple(l.strip() for l in lines if l.strip().startswith("ret "))] += 1
for rets, n in counts.items():
    print(n, rets)
