"""Verify the archived bytes and recalculate the main comparisons without a simulation."""
import csv
from hashlib import sha256
from pathlib import Path
from summary84 import compute

root = Path(__file__).resolve().parents[1]
if not __debug__:
    raise RuntimeError("Run without -O to enable numerical checks.")
manifest = (root / "SHA256SUMS.txt").read_text().splitlines()
for line in manifest:
    expected, name = line.split("  ", 1)
    assert sha256((root / name).read_bytes()).hexdigest() == expected, name
print(f"{len(manifest)} file hashes verified")

def read(phase, name):
    base = "results" if phase == 80 else "evidence"
    with (root / base / f"phase{phase}" / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))

rows = read(74, "incident")
pairs = {(r["id"], r["n"], r["method"]): r for r in rows if r["group"] == "failure"}
keys = {(i, n) for i, n, method in pairs if method == "raw"}
assert len(keys) == 60 and len({i for i, n in keys}) == 15
faces = read(73, "faces")
assert len(faces) == 336 and sum(float(r["raw"]) < 0 for r in faces) == 15
for r in faces:
    if float(r["raw"]) < 0:
        star = float(pairs[r["id"], "16", "raw"]["star"])
        assert abs(float(r["flux"]) - star) < abs(float(r["raw_flux"]) - star)
print("15 of 336 pairs failed the original entropy check. All 15 initial flux errors decreased.")
for method, target in [("checked", 7), ("path", 55)]:
    wins = sum(float(pairs[i,n,method]["gap"]) < float(pairs[i,n,"raw"]["gap"]) - 1e-12
               for i, n in keys)
    assert wins == target
    print(f"{method} mean flux improvements vs raw {wins}/60")
summary, stats = compute(read)
for row, target in zip(summary[:2], [57, 43], strict=True):
    assert row["vs_split"] == target
    print(row["metric"], "improvements vs split", target, "/ 60")
