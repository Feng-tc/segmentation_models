
"""CPU pilot of feedback-guided augmentation on the Oxford-IIIT Pet dataset."""
from __future__ import annotations

import argparse
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import tarfile
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


SEED = 2026
SIZE = 96
BATCH = 8
ROUNDS = 3
INITIAL_STEPS = 120
BRANCH_STEPS = 16
LEARNING_RATE = 3e-4
THREADS = 4
SIZES = {"train": 80, "feedback": 18, "validation": 18, "test": 49}
START = (60, 20, 20)  # Percentages: clean, dark, blurred.
METHODS = ("fixed", "random", "feedback", "swapped")
TEST_CONDITIONS = {
    "clean": (1.0, 0.0),
    "dark": (0.5, 0.0),
    "blur": (1.0, 1.5),
    "strong_dark": (0.35, 0.0),
    "strong_blur": (1.0, 2.5),
    "combined": (0.35, 2.5),
}


def archive_names(archive, name):
    with archive.extractfile(f"annotations/{name}.txt") as listing:
        return [line.split()[0] for line in listing.read().decode().splitlines()
                if line.strip() and not line.startswith("#")]


def read_pet_data(root):
    """Use official split lists; resize and decode only the sampled image/mask pairs."""
    with tarfile.open(root / "annotations.tar.gz") as labels:
        train_ids = archive_names(labels, "trainval")
        test_ids = archive_names(labels, "test")
        assert not set(train_ids) & set(test_ids)
        rng = np.random.default_rng(SEED)
        train_random = rng.permutation(train_ids).tolist()
        test_random = rng.permutation(test_ids).tolist()
        # Read a fixed reserve, so corrupt samples can be skipped in order.
        selected = set(train_random[:sum(SIZES[k] for k in ("train", "feedback", "validation")) + 32])
        selected.update(test_random[:SIZES["test"] + 32])
        masks = {}
        for name in sorted(selected):
            try:
                with labels.extractfile(f"annotations/trimaps/{name}.png") as item:
                    with Image.open(BytesIO(item.read())) as image:
                        mask = np.asarray(image.resize((SIZE, SIZE), Image.Resampling.NEAREST))
                if mask.ndim != 2 or not np.isin(mask, (1, 2, 3)).all() or not np.any(mask == 1):
                    continue
                masks[name] = np.where(mask == 3, 255, mask == 1).astype(np.uint8)
            except (KeyError, OSError, UnidentifiedImageError):
                continue
    images = {}
    with tarfile.open(root / "images.tar.gz", "r|gz") as source:
        for entry in source:
            if not entry.isfile() or not entry.name.endswith(".jpg"):
                continue
            name = Path(entry.name).stem
            if name not in masks:
                continue
            try:
                with source.extractfile(entry) as item:
                    with Image.open(BytesIO(item.read())) as image:
                        rgb = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                        images[name] = np.asarray(rgb).copy()
            except (OSError, UnidentifiedImageError):
                continue
            if len(images) == len(masks):
                break

    sampled = {}
    train_iter = (name for name in train_random if name in images)
    test_iter = (name for name in test_random if name in images)
    for split, count in SIZES.items():
        source = test_iter if split == "test" else train_iter
        try:
            sampled[split] = [next(source) for _ in range(count)]
        except StopIteration as exc:
            raise RuntimeError(f"Insufficient usable images in {split}") from exc
    all_ids = [name for split in sampled.values() for name in split]
    assert len(set(all_ids)) == sum(SIZES.values())
    data = {
        split: (
            np.stack([images[name] for name in names]).astype(np.float32) / 255,
            torch.as_tensor(np.stack([masks[name] for name in names]), dtype=torch.long),
        )
        for split, names in sampled.items()
    }
    return data, sampled


class Decode(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        layers = []
        for channels in (in_channels, out_channels):
            layers.extend((
                nn.Conv2d(channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ))
        super().__init__(*layers)


class PetUNet(nn.Module):
    """Untrained ResNet-18 encoder with a compact convolutional U-Net decoder."""
    def __init__(self):
        super().__init__()
        self.encoder = resnet18(weights=None)
        del self.encoder.fc
        self.decode16 = Decode(512 + 256, 64)
        self.decode8 = Decode(64 + 128, 32)
        self.decode4 = Decode(32 + 64, 16)
        self.decode2 = Decode(16 + 64, 8)
        self.output = nn.Conv2d(8, 2, 1)

    def forward(self, x):
        encoder = self.encoder
        x2 = encoder.relu(encoder.bn1(encoder.conv1(x)))
        x4 = encoder.layer1(encoder.maxpool(x2))
        x8 = encoder.layer2(x4)
        x16 = encoder.layer3(x8)
        encoded = encoder.layer4(x16)
        for decode, skip in ((self.decode16, x16), (self.decode8, x8),
                             (self.decode4, x4), (self.decode2, x2)):
            up = F.interpolate(encoded, size=skip.shape[-2:], mode="nearest")
            encoded = decode(torch.cat((up, skip), dim=1))
        return F.interpolate(self.output(encoded), size=x.shape[-2:], mode="bilinear", align_corners=False)


def batch_tensor(images):
    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2)


def perturb(image, dark, sigma):
    if sigma:
        image = cv2.GaussianBlur(image, (0, 0), sigma)
    return image * dark if dark != 1.0 else image


def prepare_conditions(data, condition_names):
    images, labels = data
    conditions = {}
    for name in condition_names:
        dark, sigma = TEST_CONDITIONS[name]
        frames = images if name == "clean" else np.stack([perturb(x, dark, sigma) for x in images])
        conditions[name] = batch_tensor(frames)
    return conditions, labels


@torch.inference_mode()
def evaluate(model, data):
    model.eval()
    inputs, labels = data
    answer = {}
    for condition, pictures in inputs.items():
        tp = fp = fn = 0
        for photos, mask in zip(pictures.split(16), labels.split(16)):
            pred = model(photos).argmax(1).bool()
            foreground = mask == 1
            background = mask == 0
            tp += int((pred & foreground).sum())
            fp += int((pred & background).sum())
            fn += int((~pred & foreground).sum())
        answer[condition] = {
            "tp": tp, "fp": fp, "fn": fn, "iou": tp / (tp + fp + fn),
            "miss": fn / (tp + fn),
        }
    return answer


def make_schedule(seed, count, steps):
    rng = np.random.default_rng(seed)
    return (
        rng.integers(count, size=(steps, BATCH)),
        rng.random((steps, BATCH)),
        rng.uniform(0.45, 0.65, (steps, BATCH)),
        rng.uniform(0.9, 1.8, (steps, BATCH)),
    )


def train(model, data, probability, schedule):
    images, masks = data
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()
    losses = []
    for indices, choices, light, sigma in zip(*schedule):
        current = images[indices].copy()
        for idx, u in enumerate(choices):
            if u < probability[0] / 100:
                continue
            if u < (probability[0] + probability[1]) / 100:
                current[idx] *= light[idx]
            else:
                current[idx] = perturb(current[idx], 1.0, float(sigma[idx]))
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch_tensor(current)), masks[indices], ignore_index=255)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses[-8:]))


def candidate_step(probability, condition, change):
    other = 3 - condition
    adjusted = max(10, min(probability[condition] + change, 60, 80 - probability[other]))
    result = list(probability)
    result[condition] = adjusted
    result[0] = 100 - result[1] - result[2]
    return tuple(result)


def candidates(probability, condition, rng):
    neighborhood = sorted({candidate_step(probability, c, delta)
                           for c in (1, 2) for delta in (-20, -10, 10, 20)} - {probability})
    if condition is None:
        return [neighborhood[int(i)] for i in rng.choice(len(neighborhood), 2, replace=False)]
    proposals = [candidate_step(probability, condition, delta) for delta in (10, 20)]
    unique = list(dict.fromkeys(p for p in proposals if p != probability))
    alternatives = sorted((p for p in neighborhood if p not in unique),
                          key=lambda p: (p[3-condition] == probability[3-condition],
                                         sum(abs(a-b) for a,b in zip(p,probability)), p))
    return (unique + alternatives)[:2]


def worst(scores):
    return min(scores[n]["iou"] for n in ("dark", "blur"))


def choose_branch(branches):
    base = branches[0]
    accepted = []
    for index, entry in enumerate(branches[1:], 1):
        scores, base_scores = entry["validation"], base["validation"]
        dw = worst(scores) - worst(base_scores)
        dc = scores["clean"]["iou"] - base_scores["clean"]["iou"]
        entry["delta_worst"] = dw
        entry["delta_clean"] = dc
        if dw >= 0.01 and dc >= -0.01:
            distance = sum(abs(a-b) for a,b in zip(entry["configuration"],base["configuration"]))
            accepted.append((dw, scores["clean"]["iou"], -distance, -index))
    return -max(accepted)[-1] if accepted else 0


def run(data, sample_ids, output, dataset_source):
    print("Initializing training and evaluation data", flush=True)
    t0 = perf_counter()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    cached = {k: prepare_conditions(data[k], ("clean", "dark", "blur"))
              for k in ("feedback", "validation")}
    model = PetUNet().to(memory_format=torch.channels_last)
    initial_schedule = make_schedule(SEED, SIZES["train"], INITIAL_STEPS)
    schedules = [make_schedule(SEED + 1 + i, SIZES["train"], BRANCH_STEPS)
                 for i in range(ROUNDS)]
    print(f"Training shared U-Net baseline for {INITIAL_STEPS} steps", flush=True)
    start = perf_counter()
    initial_loss = train(model, data["train"], START, initial_schedule)
    pretrain_seconds = perf_counter() - start
    init = deepcopy(model.state_dict())
    print(f"Shared training finished in {pretrain_seconds:.1f}s; loss={initial_loss:.4f}",flush=True)

    results = {
        "dataset": dataset_source,
        "seed": SEED, "sample_ids": sample_ids, "image_size": SIZE, "batch_size": BATCH,
        "initial_steps": INITIAL_STEPS, "branch_steps": BRANCH_STEPS, "rounds": ROUNDS,
        "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "cpu_threads": THREADS,
        "torch": torch.__version__, "model_parameters": sum(p.numel() for p in model.parameters()),
        "initial_seconds": pretrain_seconds, "initial_loss": initial_loss,
        "starting_configuration": START, "training_dark_range": [0.45,0.65],
        "training_blur_sigma_range": [0.9,1.8], "test_conditions": TEST_CONDITIONS,
        "methods": {},
    }

    def write():
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(output)

    write()
    final_states = {}
    for method in METHODS:
        np_rng = np.random.default_rng(SEED + 888)
        state, probability, rounds = init, START, []
        begin = perf_counter()
        for round_number, schedule in enumerate(schedules, 1):
            model.load_state_dict(state)
            feedback = evaluate(model, cached["feedback"])
            weakest = min((1,2), key=lambda k: (
                feedback[{1:"dark", 2:"blur"}[k]]["iou"],
                -feedback[{1:"dark", 2:"blur"}[k]]["miss"], k))
            direction = None
            if method == "fixed":
                configurations = [probability] * 3
            elif method == "random":
                configurations = [probability, *candidates(probability, None, np_rng)]
            else:
                direction = weakest if method == "feedback" else 3-weakest
                configurations = [probability, *candidates(probability, direction, np_rng)]
            outputs, records = [], []
            for config in configurations:
                model.load_state_dict(state)
                branch_start = perf_counter()
                loss = train(model, data["train"], config, schedule)
                outputs.append(deepcopy(model.state_dict()))
                records.append({"configuration": config, "loss": loss, "steps": BRANCH_STEPS,
                                "validation": evaluate(model, cached["validation"]),
                                "elapsed_seconds": perf_counter() - branch_start})
            selected = 0 if method == "fixed" else choose_branch(records)
            state, probability = outputs[selected], configurations[selected]
            rounds.append({"round": round_number, "weakest": {1:"dark",2:"blur"}[weakest],
                           "candidate_direction": {None: None,1:"dark",2:"blur"}[direction],
                           "feedback": feedback, "branches": records, "selected": selected,
                           "next_configuration": probability})
            print(f"{method} round {round_number}: weak={rounds[-1]['weakest']} "
                  f"selected={selected} configuration={probability}", flush=True)
        final_states[method] = state
        results["methods"][method] = {"rounds": rounds, "loop_seconds": perf_counter()-begin}
        write()

    # Test only after every group's choices have been committed.
    test = prepare_conditions(data["test"], TEST_CONDITIONS)
    model.load_state_dict(init)
    results["initial_test"] = evaluate(model, test)
    for method, state in final_states.items():
        model.load_state_dict(state)
        results["methods"][method]["test"] = evaluate(model, test)
    results["seconds_total"] = perf_counter() - t0
    write()
    print("Completed. Test IoUs:", flush=True)
    for method, record in results["methods"].items():
        scores = record["test"]
        print(method, {k: round(v["iou"]*100,3) for k,v in scores.items()}, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archives",type=Path,help="Directory containing images.tar.gz and annotations.tar.gz")
    source.add_argument("--prepared",type=Path,help="Sample created by prepare_mirror.py")
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("results.json"))
    args=parser.parse_args()
    if args.archives:
        data,ids=read_pet_data(args.archives)
        dataset_source="Oxford-IIIT Pet, official archives and official test list"
    else:
        with np.load(args.prepared) as f:
            data={split:(f[f"{split}_images"].astype(np.float32)/255,
                         torch.as_tensor(f[f"{split}_masks"],dtype=torch.long)) for split in SIZES}
            ids=json.loads(str(f["sample_ids"]))
            dataset_source=str(f["dataset_source"])
        assert {k: len(v) for k,v in ids.items()} == SIZES
        assert len(set(x for seq in ids.values() for x in seq))==sum(SIZES.values())
    print("Loaded", {k:len(v) for k,v in ids.items()},flush=True)
    run(data,ids,args.output,dataset_source)
