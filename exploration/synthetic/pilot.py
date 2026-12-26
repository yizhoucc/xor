"""CPU pilot: where should two signals interact relative to a bottleneck?"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce


D = 12
TASKS = ("match", "mixed", "sum")
MODELS = ("late", "dense", "product", "shared", "halves", "interleaved")
WIDTHS = (4, 2 * D)
BATCH_SIZE = 128
LR = 0.005


def make_blocks(n, seed):
    """One block = (x,y), (x,Py), (Px,y), (Px,Py). P swaps random pairs."""
    g = torch.Generator().manual_seed(seed)
    m = 16 * n + 64
    xy = 2 * torch.rand(m, 2, D, generator=g) - 1
    # Axes: block, stream, half, position within parity, parity. Reverse a
    # random order in each triple: swap two, leave one fixed, share P across streams.
    cells = xy.unflatten(-1, (2, D // 4, 2))
    order = torch.rand(m, 1, 2, D // 4, 2, generator=g).argsort(-2)
    perm = torch.empty_like(order).scatter_(-2, order, order.flip(-2))
    swapped = cells.gather(-2, perm.expand_as(cells)).reshape_as(xy)
    x, y = xy.unbind(1)
    px, py = swapped.unbind(1)
    blocks = torch.stack((xy, torch.stack((x, py), 1), torch.stack((px, y), 1), swapped), 1)
    match = (blocks[:, :, 0] - blocks[:, :, 1]).abs().mean(-1) < 2 / 3
    keep = (match[:, 0] != match[:, 1]) & (match[:, 0] == match[:, 3]) & (match[:, 1] == match[:, 2])
    positive = xy.double().sum((1, 2)) > 0
    ids = torch.cat([(keep & (positive == sign)).nonzero().flatten()[:n // 2]
                     for sign in (False, True)])
    if len(ids) != n:
        raise RuntimeError("Insufficient balanced blocks")
    return blocks[ids[torch.randperm(n, generator=g)]]


def dataset(blocks, task):
    xy = blocks.clone()
    if task == "mixed":
        xy[:, :, 1, D // 2:] *= -1
    x, y = xy.unbind(2)
    if task == "sum":
        labels = xy.double().sum((2, 3)) > 0
        valid = (labels == labels[:, :1]).all()
    else:
        delta = x - y
        if task == "mixed":
            delta[:, :, D // 2:] = (x + y)[:, :, D // 2:]
        labels = delta.abs().mean(-1) < 2 / 3
        grid = labels.view(-1, 2, 2)
        valid = (grid.sum(1) == 1).all() and (grid.sum(2) == 1).all()
    if not valid or labels.float().mean() != 0.5:
        raise RuntimeError(f"{task}: label balance or counterfactual check failed")
    if not (torch.equal(x[:, ::2], x[:, 1::2]) and torch.equal(y[:, :2], y[:, 2:])):
        raise RuntimeError(f"{task}: broken counterfactual pairing")
    # Check each stream in all four intersections, including after the mixed sign flip.
    marginals = xy.unflatten(-1, (2, D // 4, 2)).sort(-2).values
    if not (marginals == marginals[:, :1]).all():
        raise RuntimeError(f"{task}: changed half-by-parity marginals")
    return xy.flatten(0, 1), labels.flatten().float()


def rule(hidden):
    return nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 1, bias=False))


class Pilot(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        self.head = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 1))
        if kind == "late":
            self.left = nn.Linear(D, width // 2)
            self.right = nn.Linear(D, width // 2)
        elif kind == "dense":
            # Match the shared budget as closely as possible without a narrower hidden layer.
            h = max(width, round((3 * D * width + 64) / (2 * D + 1 + width)))
            self.project = nn.Sequential(nn.Linear(2 * D, h), nn.ReLU(), nn.Linear(h, width))
        else:
            self.project = nn.Linear(3 * D, width)
            if kind == "shared":
                self.local = rule(16)
            elif kind in ("halves", "interleaved"):
                self.local = nn.ModuleList([rule(8), rule(8)])
            elif kind != "product":
                raise ValueError(kind)

    def forward(self, xy):
        x, y = xy.unbind(1)
        if self.kind == "late":
            z = torch.cat((self.left(x), self.right(y)), 1)
        elif self.kind == "dense":
            z = self.project(xy.flatten(1))
        else:
            pairs = xy.transpose(1, 2)
            if self.kind == "product":
                local = x * y
            elif self.kind == "shared":
                local = self.local(pairs).squeeze(-1)
            else:
                a, b = self.local
                if self.kind == "halves":
                    local = torch.cat((a(pairs[:, :D // 2]), b(pairs[:, D // 2:])), 1)
                else:
                    local = torch.stack((a(pairs[:, ::2]), b(pairs[:, 1::2])), 2)
                local = local.flatten(1)
            z = self.project(torch.cat((x, y, local), 1))
        return self.head(z).squeeze(-1)


@torch.no_grad()
def evaluate(model, xy, labels):
    logits = model(xy)
    pred = (logits >= 0).view(-1, 2, 2)
    correct = pred == labels.view_as(pred)
    flips = torch.cat((pred[:, 0] != pred[:, 1], pred[:, :, 0] != pred[:, :, 1]), 1)
    return dict(bce=bce(logits, labels).item(), accuracy=correct.float().mean().item(),
                block_accuracy=correct.all(2).all(1).float().mean().item(),
                flip_rate=flips.float().mean().item())


def fit(splits, kind, width, seed, epochs):
    (x, y), (vx, vy), test = splits
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed + 1)
    model = Pilot(kind, width)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    best = math.inf
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(y), generator=shuffle).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = bce(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = bce(model(vx), vy).item()
        if not math.isfinite(val):
            raise RuntimeError(f"Nonfinite validation loss: {kind}, width={width}, seed={seed}")
        if val < best:
            best, selected, state = val, epoch, deepcopy(model.state_dict())
    model.load_state_dict(state)
    result = dict(kind=kind, width=width, seed=seed,
                  parameters=sum(p.numel() for p in model.parameters()),
                  selected_epoch=selected, validation_bce=best, test=evaluate(model, *test))
    if kind == "dense":
        result["dense_hidden"] = model.project[0].out_features
    return state, result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], row["kind"], row["width"], row["parameters"]].append(row["test"])
    summary = []
    for (task, kind, width, params), metrics in groups.items():
        scores = {}
        for key in metrics[0]:
            values = [m[key] for m in metrics]
            scores[key] = dict(mean=statistics.mean(values), sd=statistics.pstdev(values))
        summary.append(dict(task=task, kind=kind, width=width, parameters=params,
                            n_seeds=len(metrics), test=scores))
    return summary


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="One update per model, one seed.")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    root = (Path(__file__).resolve().parents[1] / "runs").resolve()
    if root not in out.parents:
        parser.error("--out-dir must be a subdirectory of exploration/runs/")
    out.mkdir(parents=True, exist_ok=True)
    raw, grouped = out / "raw.json", out / "grouped.json"
    if raw.exists() or grouped.exists():
        parser.error("Output already contains results. Choose another directory.")
    checkpoints = out / "checkpoints"
    if checkpoints.exists():
        parser.error("Output already contains checkpoints/. Choose another directory.")
    checkpoints.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sizes = (16, 8, 8) if args.smoke else (512, 128, 256)
    seeds = [100] if args.smoke else [1100, 2200, 3300]
    epochs = 1 if args.smoke else 24
    config = dict(smoke=args.smoke, blocks=dict(zip(("train", "validation", "test"), sizes)),
                  epochs=epochs, batch_size=BATCH_SIZE, lr=LR, d=D, torch=str(torch.__version__))
    rows = []
    for seed in seeds:
        data_seeds = [seed + k for k in (2, 3, 4)]
        blocks = [make_blocks(n, s) for n, s in zip(sizes, data_seeds)]
        # A permutation or sign change of a stream must not recur in another block.
        keys = torch.cat(blocks)[:, 0].abs().sort(-1).values.reshape(-1, D)
        if len(torch.unique(keys, dim=0)) != len(keys):
            raise RuntimeError("Repeated stream across blocks or splits")
        for task in TASKS:
            splits = [dataset(block, task) for block in blocks]
            for width in WIDTHS:
                for kind in MODELS:
                    state, row = fit(splits, kind, width, seed, epochs)
                    path = checkpoints / f"{task}_{kind}_w{width}_s{seed}.pt"
                    row.update(task=task, data_seeds=data_seeds, shuffle_seed=seed + 1,
                               checkpoint=str(path.relative_to(out)))
                    torch.save(dict(config=config, result=row, state_dict=state), path)
                    rows.append(row)
            print(f"Finished {task}, seed={seed}", flush=True)
    write_json(raw, dict(config=config, runs=rows))
    write_json(grouped, summarize(rows))


if __name__ == "__main__":
    main()
