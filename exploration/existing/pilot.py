"""Frozen single-gate interventions in the constrained Seq-MNIST model."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch import nn
import torchvision

from model.seq_rnn import SeqMinGatedRNN


CHECKPOINTS = {
    42: "exp/seq_mnist_min_gated_20260726_164244_9e3fb537/best_model_seed42.pth",
    44: "exp/seq_mnist_min_gated_20260726_164244_0883b99c/best_model_seed44.pth",
}
GATES = ("inner_net1", "inner_net2")
STRIDE = 16


def load_model(seed, device):
    state = torch.load(CHECKPOINTS[seed], map_location="cpu", weights_only=True)
    model = SeqMinGatedRNN(hidden_size=128, inner_hidden=32)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def images(root, train, count, seed):
    ds = torchvision.datasets.MNIST(root, train=train, download=False,
                                    transform=torchvision.transforms.ToTensor())
    ids = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:count]
    if len(ids) != count:
        raise ValueError("Not enough MNIST images")
    xs, ys = zip(*(ds[i] for i in ids.tolist()))
    return torch.stack(xs).reshape(count, 784, 1), torch.tensor(ys), ids.tolist()


def trace(model, batches, seed):
    """Use the same random per-image, per-step offsets for both gates and hosts."""
    samples = {key: [] for key in GATES}
    sizes = [len(batch) for batch in batches]
    steps = batches[0].size(1)
    offsets = torch.randint(STRIDE, (sum(sizes), steps, 1),
                            generator=torch.Generator().manual_seed(seed))
    offsets = offsets.to(batches[0].device).split(sizes)
    base = torch.arange(0, max(sizes) * model.hidden_size, STRIDE,
                        device=batches[0].device).view(max(sizes), -1)

    def capture(module, args, output):
        rows = samples[names[module]]
        batch, step = divmod(len(rows), steps)
        keep = (base[:sizes[batch]] + offsets[batch][:, step]).flatten()
        rows.append(torch.cat((args[0][keep], output[keep]), dim=1))

    names = {getattr(model.cell, name): name for name in GATES}
    handles = [gate.register_forward_hook(capture) for gate in names]
    try:
        logits = forward(model, batches)
    finally:
        for handle in handles:
            handle.remove()
    return logits, {k: torch.cat(v).cpu() for k, v in samples.items()}


def forward(model, batches):
    logits = torch.cat([model(x).cpu() for x in batches])
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    return logits


def basis(pairs, kind):
    u, v = pairs.unbind(dim=1)
    if kind == "sum_diff":
        u, v = u + v, u - v
    terms = [torch.ones_like(u), u, v, u.square(), v.square()]
    if kind == "full_quadratic":
        terms.append(u * v)
    return torch.stack(terms, dim=1)


def fit(matrix, target):
    # Estimate the small set of coefficients on CPU only.
    return torch.linalg.lstsq(matrix.double(), target.double(), driver="gelsd").solution


def product_check(train_x, test_x):
    x, z = train_x.double(), test_x.double()
    coef = fit(basis(x, "sum_diff"), x.prod(dim=1))
    error = (basis(z, "sum_diff") @ coef - z.prod(dim=1)).abs().max().item()
    if not error < 1e-8:
        raise ValueError(f"Rotated product recovery failed: {error}")
    return error


class Quadratic(nn.Module):
    def __init__(self, train_x, train_y, kind):
        super().__init__()
        self.kind = kind
        coef = fit(basis(train_x.double(), kind), train_y)
        self.register_buffer("coef", coef.float())

    def forward(self, pairs):
        return basis(pairs, self.kind) @ self.coef


class Calibrated(nn.Module):
    def __init__(self, donor, predictions, train_y):
        super().__init__()
        design = torch.cat((torch.ones_like(predictions), predictions), dim=1)
        self.register_buffer("coef", fit(design, train_y).float().flatten())
        self.donor = donor

    def forward(self, pairs):
        return self.coef[0] + self.coef[1] * self.donor(pairs)


class Selective(nn.Module):
    """Run the true gate on exactly k units per image and step."""

    def __init__(self, original, simple, width, k, random_seed):
        super().__init__()
        self.original, self.simple = original, simple
        self.width, self.k = width, k
        self.calls = 0
        self.rng = None
        if random_seed is not None:
            device = next(original.parameters()).device
            self.rng = torch.Generator(device=device).manual_seed(random_seed)

    def forward(self, pairs):
        if self.rng is None:
            score = pairs.square().sum(dim=1)
        else:
            score = torch.rand(len(pairs), device=pairs.device, generator=self.rng)
        groups = score.view(-1, self.width)
        idx = groups.topk(self.k, dim=1).indices
        offset = torch.arange(len(groups), device=pairs.device)[:, None] * self.width
        chosen = (idx + offset).flatten()
        result = self.simple(pairs)
        result.index_copy_(0, chosen, self.original(pairs.index_select(0, chosen)))
        self.calls += chosen.numel()
        return result


def predict_gate(gate, x, device):
    return torch.cat([gate(chunk.to(device)).cpu() for chunk in x.split(8192)])


def metrics(logits, labels, baseline):
    pred, ref = logits.argmax(1), baseline.argmax(1)
    return {
        "accuracy": (pred == labels).float().mean().item(),
        "cross_entropy": nn.functional.cross_entropy(logits, labels).item(),
        "flips": (pred != ref).sum().item(),
        "predictions": pred.tolist(),
    }


def intervention(model, donor, name, train, test, batches, labels, baseline, args):
    original = getattr(model.cell, name)
    x, y = train[:, :2], train[:, 2:]
    z, target = test[:, :2], test[:, 2:]
    result = {
        "calibration_pairs": len(x), "evaluation_pairs": len(z),
        "product_max_abs_error": product_check(x, z),
    }
    alternatives = {key: Quadratic(x, y, key).to(args.device)
                    for key in ("additive", "sum_diff", "full_quadratic")}
    simple = alternatives["additive"]
    if donor is not None:
        other = getattr(donor.cell, name)
        alternatives["swap"] = other
        donor_output = predict_gate(other, x, args.device)
        alternatives["swap_affine"] = Calibrated(other, donor_output, y).to(args.device)

    # Local fit on the unchanged model's test trajectory, before any intervention.
    for key, gate in alternatives.items():
        output = predict_gate(gate, z, args.device)
        result[key] = {"gate_rmse": (output - target).square().mean().sqrt().item()}
        if hasattr(gate, "coef"):
            result[key]["coefficients"] = gate.coef.flatten().tolist()

    for key, rng in (("intensity", None), ("random", args.seed + 2)):
        alternatives[key] = Selective(original, simple, model.hidden_size, args.keep, rng)
        result[key] = {}

    # Full recurrence, so later inputs reflect previous replacements.
    try:
        for key, gate in alternatives.items():
            setattr(model.cell, name, gate.eval())
            result[key].update(metrics(forward(model, batches), labels, baseline))
            if isinstance(gate, Selective):
                if gate.calls != len(labels) * 784 * args.keep:
                    raise ValueError(f"Incorrect gate budget: {gate.calls}")
                result[key]["original_calls"] = gate.calls
    finally:
        setattr(model.cell, name, original)
    restored = forward(model, batches)
    torch.testing.assert_close(restored, baseline, rtol=0, atol=0)
    result["restored"] = metrics(restored, labels, baseline)
    return result


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    train, _, train_ids = images(args.data, True, args.calib, args.seed)
    test, labels, test_ids = images(args.data, False, args.evaluate, args.seed + 1)
    calibration = train.to(args.device).split(args.batch_size)
    evaluation = test.to(args.device).split(args.batch_size)
    seeds = [args.host_seed] if args.no_swap else list(CHECKPOINTS)
    models = {s: load_model(s, args.device) for s in seeds}
    report = {
        "options": vars(args), "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "model": "SeqMinGatedRNN", "trace_stride": STRIDE,
        "trace_seeds": {"train": args.seed + 3, "test": args.seed + 4},
        "train_indices": train_ids, "test_indices": test_ids, "test_labels": labels.tolist(),
        "checkpoints": {s: {"path": CHECKPOINTS[s], "sha256": hashlib.sha256(
            Path(CHECKPOINTS[s]).read_bytes()).hexdigest()} for s in seeds},
        "hosts": {},
    }
    for seed, model in models.items():
        if args.host_seed is not None and args.host_seed != seed:
            continue
        donor_seed = next((s for s in seeds if s != seed), None)
        print(f"host={seed} donor={donor_seed} train={len(train)} test={len(test)}")
        _, train_trace = trace(model, calibration, report["trace_seeds"]["train"])
        baseline, test_trace = trace(model, evaluation, report["trace_seeds"]["test"])
        row = {"donor": donor_seed, "baseline": metrics(baseline, labels, baseline)}
        for name in GATES:
            print(f"host={seed} gate={name}")
            row[name] = intervention(model, models.get(donor_seed), name, train_trace[name],
                                     test_trace[name], evaluation, labels, baseline, args)
        report["hosts"][seed] = row
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--host-seed", type=int, choices=CHECKPOINTS)
    parser.add_argument("--no-swap", action="store_true")
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--keep", type=int, default=8)
    parser.add_argument("--calib", type=int)
    parser.add_argument("--evaluate", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    if args.no_swap and args.host_seed is None:
        args.host_seed = 42
    for key, small, normal, limit in (("calib", 4, 32, 64), ("evaluate", 8, 128, 256),
                                      ("batch_size", 8, 32, 64)):
        if getattr(args, key) is None:
            setattr(args, key, small if args.smoke else normal)
        if not 1 <= getattr(args, key) <= limit:
            parser.error(f"{key} must be in [1, {limit}]")
    if not 1 <= args.keep < 128:
        parser.error("--keep must be in [1, 127]")
    path = Path(args.out_dir) / "existing.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        parser.error(f"Output already exists: {path}")
    payload = json.dumps(run(args), indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as out:
        out.write(payload + "\n")
    print(path)


if __name__ == "__main__":
    main()
