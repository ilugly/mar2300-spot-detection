"""Train the spot detector and rank candidate centers on complete frames."""

from collections import Counter, defaultdict
from collections.abc import Callable
from math import hypot, isfinite
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import DEVICES
from .dataset import Frame, Point, validate_bounds
from .image import DEFAULT_CENTER_RADIUS_PX, read_mar2300
from .model import SpotCNN, point_target, spot_loss
from .progress import Progress, silent

PATCH_SIZE = 32
TARGET_RADIUS = 2
MATCH_RADIUS = 5
EVALUATION_LIMITS = (25, 100)
RANKINGS = ("cnn", "contrast")


def _normalize(counts: np.ndarray) -> np.ndarray:
    return np.log1p(counts.astype(np.float32)) / 5


def _spot_points(frame: Frame, shape: tuple[int, int]) -> tuple[Point, ...]:
    validate_bounds(frame.points, shape)
    h, w = shape
    return tuple(
        p for p in frame.points
        if not ((w - 1) // 2 <= p.x <= w // 2 and (h - 1) // 2 <= p.y <= h // 2)
    )


def _training_patches(frames: list[Frame], seed: int, progress: Progress) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    inputs = []
    targets = []
    half = PATCH_SIZE // 2
    for index, frame in enumerate(frames):
        progress(f"Подготовка фрагментов · {frame.image.name}", index, len(frames))
        if not frame.points and not frame.complete:
            continue
        counts = read_mar2300(frame.image).counts
        height, width = counts.shape
        annotations = _spot_points(frame, counts.shape)
        if not annotations and not frame.complete:
            continue
        padded = np.pad(counts, half)
        # Use an equal number of patches near recorded spots and sampled
        # background patches. Explicitly annotated empty frames also contribute.
        labels = np.array([(p.x, p.y) for p in annotations]).reshape(-1, 2)
        offsets = rng.integers(-6, 7, size=(len(labels), 2))
        centers = [
            (int(np.clip(round(p.x) + dx, 0, width - 1)),
             int(np.clip(round(p.y) + dy, 0, height - 1)))
            for p, (dx, dy) in zip(annotations, offsets)
        ]
        candidates = np.column_stack((rng.integers(width, size=256), rng.integers(height, size=256)))
        distances = np.abs(candidates[:, None] - labels)
        outside_targets = (distances > half + TARGET_RADIUS).any(axis=2).all(axis=1)
        candidates = candidates[outside_targets]
        values = counts[candidates[:, 1], candidates[:, 0]]
        inside_detector = values > 0
        candidates, values = candidates[inside_detector], values[inside_detector]
        if len(candidates):
            background_count = min(max(len(labels), 1), len(candidates))
            # Alternate between ordinary background and brighter structures.
            bright = np.argsort(values)[-max(1, len(values) // 10):]
            chosen = rng.choice(len(candidates), size=(background_count + 1) // 2)
            chosen_bright = rng.choice(bright, size=background_count // 2)
            centers.extend(candidates[np.concatenate((chosen, chosen_bright))].tolist())

        for x, y in centers:
            left, top = x - half, y - half
            points = tuple(
                Point(p.x - left, p.y - top) for p in annotations
                if left <= p.x <= left + PATCH_SIZE - 1 and top <= p.y <= top + PATCH_SIZE - 1
            )
            inputs.append(_normalize(padded[y:y + PATCH_SIZE, x:x + PATCH_SIZE]))
            targets.append(point_target((PATCH_SIZE, PATCH_SIZE), points, TARGET_RADIUS))
    if not inputs:
        raise ValueError("Training requires usable patches")
    return torch.from_numpy(np.stack(inputs))[:, None], torch.from_numpy(np.stack(targets))[:, None]


def train(
    frames: list[Frame], output: Path, epochs: int, device: str, seed: int, *,
    init_checkpoint: Path | None = None, learning_rate: float = 0.001, progress: Progress = silent,
) -> dict:
    if device not in DEVICES:
        raise ValueError(f"Unsupported device: {device}")
    training = [frame for frame in frames if frame.split == "train"]
    if not any(frame.points for frame in training):
        raise ValueError("Training requires annotated points in the train split")
    if epochs < 1 or seed < 0:
        raise ValueError("Expected positive epochs and a nonnegative seed")
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Expected a finite positive learning rate")
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(seed)
    model = SpotCNN().to(device) if init_checkpoint is None else load_model(init_checkpoint, device)
    model.train()
    inputs, targets = _training_patches(training, seed, progress)
    positive = int(targets.sum())
    if positive == 0:
        raise ValueError("Training requires annotated points outside the frame center")
    weight = (targets.numel() - positive) / positive
    inputs, targets = inputs.to(device), targets.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        batches = torch.randperm(len(inputs)).to(device).split(32)
        for index, batch in enumerate(batches):
            progress(f"Эпоха {epoch + 1} из {epochs}", index, len(batches))
            optimizer.zero_grad()
            loss = spot_loss(model(inputs[batch]), targets[batch], weight)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        history.append(total.item() / len(inputs))
    progress("Запись весов", epochs, epochs)
    with output.open("xb") as stream:
        torch.save(model.cpu().state_dict(), stream)
    return {
        "checkpoint": str(output), "device": device, "seed": seed, "epochs": epochs,
        "init_checkpoint": str(init_checkpoint) if init_checkpoint is not None else None,
        "learning_rate": learning_rate,
        "frames": len(training), "patches": len(inputs), "positive_weight": weight,
        "training_loss": history,
    }


def load_model(checkpoint: Path, device: str) -> SpotCNN:
    if device not in DEVICES:
        raise ValueError(f"Unsupported device: {device}")
    model = SpotCNN()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def _box_mean(image: torch.Tensor, width: int) -> torch.Tensor:
    radius = width // 2
    horizontal = F.avg_pool2d(image, (1, width), stride=1, padding=(0, radius))
    return F.avg_pool2d(horizontal, (width, 1), stride=1, padding=(radius, 0))


def _local_contrast(log_counts: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    support = valid.to(log_counts.dtype)
    center = _box_mean(log_counts, 3) / _box_mean(support, 3).clamp_min(1e-6)
    neighborhood = _box_mean(log_counts, 21) / _box_mean(support, 21).clamp_min(1e-6)
    return center - neighborhood


@torch.inference_mode()
def predict(
    model: SpotCNN, counts: np.ndarray, limit: int, *, min_score: float = 0.0, ranking: str = "cnn",
    center_radius_px: int = DEFAULT_CENTER_RADIUS_PX, check_cancelled: Callable[[], None] | None = None,
) -> list[dict]:
    if center_radius_px < 0:
        raise ValueError("Center exclusion radius must be nonnegative")
    if limit < 1:
        raise ValueError("Expected a positive candidate limit")
    if not 0 <= min_score <= 1:
        raise ValueError("Minimum score must be between 0 and 1")
    if ranking not in RANKINGS:
        raise ValueError(f"Unknown candidate ranking: {ranking}")
    height, width = counts.shape
    cy, cx = (height - 1) / 2, (width - 1) / 2
    if center_radius_px >= hypot(cx, cy):
        return []
    if check_cancelled is not None:
        check_cancelled()
    device = next(model.parameters()).device
    image = torch.from_numpy(_normalize(counts))[None, None].to(device)
    scores = torch.empty_like(image)
    # Three padded 3×3 convolutions need a three-pixel halo at tile seams.
    for top in range(0, height, 256):
        if check_cancelled is not None:
            check_cancelled()
        bottom = min(top + 256, height)
        start, stop = max(0, top - 3), min(height, bottom + 3)
        tile_scores = model(image[:, :, start:stop])
        scores[:, :, top:bottom] = tile_scores[:, :, top - start:bottom - start]
    if check_cancelled is not None:
        check_cancelled()
    valid = image > 0
    if ranking == "contrast":
        scores += _local_contrast(image * 5, valid)
    scores = scores.masked_fill(~valid, -torch.inf)
    # An even-length axis has two pixels adjoining its geometric midpoint.
    scores[:, :, (height - 1) // 2:height // 2 + 1, (width - 1) // 2:width // 2 + 1] = -torch.inf
    if center_radius_px:
        # Only allocate the small rectangle surrounding the excluded disk.
        top, left = max(0, height // 2 - center_radius_px), max(0, width // 2 - center_radius_px)
        bottom = min(height, int(cy) + center_radius_px + 1)
        right = min(width, int(cx) + center_radius_px + 1)
        y, x = np.ogrid[top:bottom, left:right]
        disk = (y - cy) ** 2 + (x - cx) ** 2 <= center_radius_px ** 2
        scores[:, :, top:bottom, left:right].masked_fill_(torch.from_numpy(disk).to(device), -torch.inf)
    maxima = F.max_pool2d(scores, (1, 9), stride=1, padding=(0, 4))
    maxima = F.max_pool2d(maxima, (9, 1), stride=1, padding=(4, 0))
    peaks = scores.masked_fill(scores != maxima, -torch.inf)
    values, indices = peaks.flatten().topk(min(limit, height * width))
    return [
        {"x": index % width, "y": index // width, "score": score}
        for index, score in zip(indices.cpu().tolist(), values.sigmoid().cpu().tolist())
        if score > 0 and score >= min_score
    ]


def evaluate(
    model: SpotCNN, frames: list[Frame], split: str, *,
    min_score: float = 0.0, ranking: str = "cnn", match_radius: float = MATCH_RADIUS, details: bool = False,
    center_radius_px: int = DEFAULT_CENTER_RADIUS_PX, progress: Progress = silent,
) -> dict:
    if not isfinite(match_radius) or match_radius < 0:
        raise ValueError("Match radius must be finite and nonnegative")
    totals = defaultdict(Counter)
    frame_results = []
    selected_frames = [frame for frame in frames if frame.split == split and (frame.points or frame.complete)]
    for index, frame in enumerate(selected_frames):
        progress(frame.image.name, index, len(selected_frames))
        counts = read_mar2300(frame.image).counts
        annotations = _spot_points(frame, counts.shape)
        if not annotations and not frame.complete:
            continue
        candidates = predict(model, counts, max(EVALUATION_LIMITS), min_score=min_score, ranking=ranking,
                             center_radius_px=center_radius_px)
        total = totals[frame.experiment]
        total["frames"] += 1
        total["points"] += len(annotations)
        if frame.complete:
            total["complete_frames"] += 1
            total["complete_points"] += len(annotations)
        nearby = [
            {index for index, point in enumerate(annotations)
             if hypot(point.x - candidate["x"], point.y - candidate["y"]) <= match_radius}
            for candidate in candidates
        ]
        frame_matches = {}
        for limit in EVALUATION_LIMITS:
            selected = candidates[:limit]
            matches = set().union(*nearby[:limit])
            frame_matches[limit] = matches
            total[f"candidates_at_{limit}"] += len(selected)
            total[f"matched_at_{limit}"] += len(matches)
            if frame.complete:
                hits = sum(bool(points) for points in nearby[:limit])
                total[f"complete_matches_at_{limit}"] += hits
                total[f"false_positives_at_{limit}"] += len(selected) - hits
        if details:
            matched = frame_matches[max(EVALUATION_LIMITS)]
            result = {
                "image": str(frame.image),
                "experiment": frame.experiment,
                "complete": frame.complete,
                "points": len(annotations),
                "candidates": len(candidates),
                "matched": {limit: len(pairs) for limit, pairs in frame_matches.items()},
                "missed": [
                    {"x": point.x, "y": point.y}
                    for index, point in enumerate(annotations) if index not in matched
                ],
            }
            if frame.complete:
                result["false_positives"] = [
                    candidate for index, candidate in enumerate(candidates) if not nearby[index]
                ]
            frame_results.append(result)
    if not totals:
        raise ValueError(f"No annotated frames in the {split} split")

    def summarize(total: Counter) -> dict:
        report = dict(total)
        for limit in EVALUATION_LIMITS:
            report[f"recall_at_{limit}"] = (
                total[f"matched_at_{limit}"] / total["points"] if total["points"] else None
            )
            if total["complete_frames"]:
                matched = total[f"complete_matches_at_{limit}"]
                predicted = matched + total[f"false_positives_at_{limit}"]
                report[f"precision_on_complete_frames_at_{limit}"] = matched / predicted if predicted else None
        return report

    combined = Counter()
    for total in totals.values():
        combined.update(total)
    report = {
        "split": split, "match_radius_px": match_radius, "min_score": min_score, "ranking": ranking,
        "center_radius_px": center_radius_px, "overall": summarize(combined),
        "experiments": {experiment: summarize(total) for experiment, total in totals.items()},
    }
    if details:
        report["frame_results"] = frame_results
    return report
