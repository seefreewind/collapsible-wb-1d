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

for version, expected in [('1.0.0', (1007, 644)), ('1.0.1', (0, 0))]:
    scan = read(92, 'v' + version)
    assert len(scan) == 6
    def total(field):
        return sum(int(r[field]) for r in scan)
    assert (total('stored'), total('rounded_away')) == (3444, 1680)
    assert (total('mismatch'), total('negative_beyond_roundoff')) == expected
    print(f"v{version} pressure scan: {expected[0]} mismatches, {expected[1]} negative beyond roundoff")

# Detect a mixed-version timing table even if its checksum was regenerated.
from summary82 import summarize, common_bins

matched = read(82, 'matched')
assert (root/'evidence/phase82/matched.csv').read_bytes() == (root/'results/phase82/matched.csv').read_bytes()
work = read(82, 'work')
timing, selected = summarize(work, matched)
bins = common_bins(read(82, 'bins'), read(82, 'selected'), work)
for name, rows in [('summary', timing), ('selected', selected), ('common', bins)]:
    archived = read(82, name)
    for a, b in zip(archived, rows, strict=True):
        assert a.keys() == b.keys()
        for key, v in b.items():
            if a[key] != str(v):
                from math import isclose
                assert isclose(float(a[key]), float(v), rel_tol=1e-13, abs_tol=1e-15), (name, key)
print(f"{len(matched)} matched-storage rows and {len(work)} work rows checked")
