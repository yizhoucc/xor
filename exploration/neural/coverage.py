"""Count trial coverage for a Steinmetz 2019 ALF session or Cori ONE v3 parts."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np


SCALE = 1_000_000  # integer keys avoid floating-point mismatch in L - R
MIN_INCLUDED = 10


def vector(folder, field):
    path = folder / f"{field}.npy"
    x = np.load(path, allow_pickle=False)
    if x.ndim == 2 and 1 in x.shape:
        x = x.reshape(-1)
    if x.ndim != 1 or x.dtype.kind not in "buif" or not np.isfinite(x).all():
        raise ValueError(f"{path.name}: expected a finite numeric vector")
    return x


def contrasts(folder, prefix):
    keys = []
    for side in ("Left", "Right"):
        x = vector(folder, prefix + side)
        if np.any((x < 0) | (x > 1)):
            raise ValueError(f"{prefix}{side}: expected contrast fractions in [0, 1]")
        keys.append(np.rint(x.astype(float) * SCALE).astype(int).tolist())
    return list(zip(*keys, strict=True))


def summarize(rows):
    choices = Counter(c for c, _ in rows)
    return dict(n=len(rows), left=choices[1], right=choices[-1], nogo=choices[0],
                repNum=dict(sorted(Counter(r for _, r in rows).items())))


def coverage(folder):
    active = contrasts(folder, "trials.visualStim_contrast")
    choice = vector(folder, "trials.response_choice")
    included = vector(folder, "trials.included")
    rep = vector(folder, "trials.repNum")
    if not active or not np.isin(choice, [-1, 0, 1]).all():
        raise ValueError("Empty session or unexpected response_choice")
    if not np.isin(included, [0, 1]).all() or not np.equal(rep, np.floor(rep)).all():
        raise ValueError("Expected binary included and integer repNum")

    raw, kept = defaultdict(list), defaultdict(list)
    for key, c, use, r in zip(active, choice, included, rep, strict=True):
        raw[key].append((int(c), int(r)))
        if use:
            kept[key].append((int(c), int(r)))

    passive = None
    if any((folder / f"passiveVisual.contrast{s}.npy").exists() for s in ("Left", "Right")):
        passive = Counter(contrasts(folder, "passiveVisual.contrast"))

    levels = sorted({v for pair in raw for v in pair})
    if len(levels) > 64:
        raise ValueError("Unexpectedly many task contrast levels; check input format")
    grid = []
    by_diff = defaultdict(list)
    for left, right in product(levels, repeat=2):
        key = (left, right)
        grid.append(dict(L=left / SCALE, R=right / SCALE, all=summarize(raw[key]),
                         included=summarize(kept[key]),
                         mirror_n=len(kept[right, left]) if left != right else None,
                         passive=None if passive is None else passive[key]))
        if kept[key]:
            by_diff[left - right].append(key)

    same_diff = []
    pairs = []
    for diff, cells in sorted(by_diff.items()):
        if len(cells) >= 2:
            same_diff.append(dict(diff=diff / SCALE, sums=[sum(k) / SCALE for k in cells]))
        if diff <= 0:
            continue
        # At fixed L - R, increasing L also orders the cells by L + R.
        mirrored = [k for k in cells if kept[k[::-1]]]
        for low, high in combinations(mirrored, 2):
            counts = [len(kept[k]) for k in (low, low[::-1], high, high[::-1])]
            pairs.append(dict(abs_diff=diff / SCALE, sums=[sum(k) / SCALE for k in (low, high)],
                              counts=counts, eligible=min(counts) >= MIN_INCLUDED))
    return dict(session=folder.name, n_trials=len(active), n_included=int(included.sum()),
                min_included_per_cell=MIN_INCLUDED, grid=grid, same_diff=same_diff, pairs=pairs,
                has_eligible_pair=any(p["eligible"] for p in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--one-parts", action="store_true",
                        help="Read four Cori ONE v3 ZIP ranges from --session-dir on Slurm")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    source, target = args.session_dir.resolve(), args.out_dir.resolve()
    if target.is_relative_to(source):
        parser.error("Keep the output directory outside the source session")
    if args.one_parts:
        from .one_parts import one_session

        with one_session(source) as folder:
            result = coverage(folder)
    else:
        result = coverage(source)
    target.mkdir(parents=True, exist_ok=True)
    output = target / "coverage.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{output}: has_eligible_pair={result['has_eligible_pair']}")


if __name__ == "__main__":
    main()
