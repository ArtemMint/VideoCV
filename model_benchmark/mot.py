"""VisDrone-MOT sequence discovery, Hungarian matching, and MOTA/IDF1 evaluation."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class MotSequence:
    """Pair of frame directory and ground-truth CSV annotation file for one MOT clip."""

    name: str
    frames_dir: Path
    annotations: Path


@dataclass(frozen=True)
class MotDetection:
    """Single detection or ground-truth box in ``(x1, y1, x2, y2)`` pixel coordinates."""

    track_id: int | None
    class_id: int
    box: tuple[float, float, float, float]


def _image_directory(sequence_dir: Path) -> Path | None:
    """Locate the directory containing frame images inside a candidate sequence folder."""
    for name in ("img1", "images", "frames"):
        candidate = sequence_dir / name
        if candidate.is_dir():
            return candidate
    if any(path.suffix.lower() in IMAGE_SUFFIXES for path in sequence_dir.iterdir()):
        return sequence_dir
    return None


def _sequence_for_annotation(root: Path, annotation: Path) -> Path | None:
    """Resolve the frame sequence directory matching a ``gt.txt`` or ``<seq>.txt`` file."""
    if annotation.name.lower() == "gt.txt":
        if _image_directory(annotation.parent.parent) is not None:
            return annotation.parent.parent
        if _image_directory(annotation.parent) is not None:
            return annotation.parent
        return annotation.parent.parent

    candidates = [
        annotation.parent.parent / "sequences" / annotation.stem,
        annotation.parent.parent / annotation.stem,
        root / "sequences" / annotation.stem,
        root / annotation.stem,
    ]
    for candidate in candidates:
        if candidate.is_dir() and _image_directory(candidate) is not None:
            return candidate

    for candidate in root.rglob(annotation.stem):
        if candidate.is_dir() and _image_directory(candidate) is not None:
            return candidate
    return None


def discover_mot_sequences(dataset_root: Path) -> list[MotSequence]:
    """Discover all valid MOT sequence/annotation pairs under ``dataset_root``."""
    root = Path(dataset_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"MOT dataset directory does not exist: {root}")

    annotation_files = set(root.rglob("gt.txt"))
    for annotation_dir in (p for p in root.rglob("annotations") if p.is_dir()):
        annotation_files.update(annotation_dir.glob("*.txt"))

    sequences: dict[Path, MotSequence] = {}
    for annotation in sorted(annotation_files):
        sequence_dir = _sequence_for_annotation(root, annotation)
        if sequence_dir is None:
            continue
        frames_dir = _image_directory(sequence_dir)
        if frames_dir is None:
            continue
        if not any(path.suffix.lower() in IMAGE_SUFFIXES for path in frames_dir.iterdir()):
            continue
        sequences[sequence_dir] = MotSequence(
            name=sequence_dir.name,
            frames_dir=frames_dir,
            annotations=annotation,
        )

    if not sequences:
        raise ValueError(
            "No VisDrone-MOT sequences found. Expected sequences/<name>/<frame>.jpg "
            "with annotations/<name>.txt, or <sequence>/img1 and <sequence>/gt/gt.txt."
        )
    return [sequences[path] for path in sorted(sequences)]


def _frame_number(frame_path: Path, ordinal: int) -> int:
    """Parse integer frame index from filename stem, falling back to 1-based ordinal."""
    try:
        return int(frame_path.stem)
    except ValueError:
        return ordinal


def _frame_sort_key(frame_path: Path) -> tuple[int, int, str]:
    """Sort numeric frame filenames chronologically (e.g. ``2.jpg`` before ``10.jpg``)."""
    try:
        return (0, int(frame_path.stem), frame_path.name)
    except ValueError:
        return (1, 0, frame_path.name)


def read_mot_annotations(annotation_path: Path) -> dict[int, list[MotDetection]]:
    """Parse VisDrone-MOT CSV annotations into ``{frame_number: [MotDetection, ...]}``.

    VisDrone categories ``1..10`` are shifted to 0-based YOLO class IDs ``0..9``;
    ignored regions (``score <= 0``, ``track_id < 0``, or out-of-range categories)
    are skipped per the official VisDrone-MOT evaluation protocol.
    """
    frames: dict[int, list[MotDetection]] = {}
    with annotation_path.open("r", encoding="utf-8", newline="") as annotation_file:
        for line_number, row in enumerate(csv.reader(annotation_file), start=1):
            if not row or all(not value.strip() for value in row):
                continue
            if len(row) < 8:
                raise ValueError(
                    f"Invalid VisDrone-MOT annotation at {annotation_path}:{line_number}; "
                    "expected at least 8 columns"
                )
            frame_number, track_id = int(row[0]), int(row[1])
            x, y, width, height = map(float, row[2:6])
            score, category = float(row[6]), int(row[7])
            if score <= 0 or track_id < 0 or not (1 <= category <= 10):
                continue
            if width <= 0 or height <= 0:
                continue
            frames.setdefault(frame_number, []).append(
                MotDetection(
                    track_id=track_id,
                    class_id=category - 1,
                    box=(x, y, x + width, y + height),
                )
            )
    return frames


def _prediction_detections(result: Any) -> list[MotDetection]:
    """Extract tracked detections from one Ultralytics ``Results`` object."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    detections: list[MotDetection] = []
    for box in boxes:
        coords = tuple(float(value) for value in box.xyxy[0])
        track_id = getattr(box, "id", None)
        detections.append(
            MotDetection(
                track_id=int(track_id[0]) if track_id is not None else None,
                class_id=int(box.cls[0]),
                box=(coords[0], coords[1], coords[2], coords[3]),
            )
        )
    return detections


def _iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union between two ``(x1, y1, x2, y2)`` boxes."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _maximum_weight_assignment(
    weights: Sequence[Sequence[float]],
) -> list[tuple[int, int]]:
    """Solve rectangular maximum-weight bipartite matching via the Hungarian algorithm.

    Implementation notes:
    - Implemented in pure Python so ``model_benchmark`` stays free of ``scipy``.
    - Converts maximization to minimization by negating ``weights`` and padding
      rectangular matrices to ``size x size`` with zero-cost dummy entries.
    - Uses 1-indexed arrays with column ``0`` as a sentinel root for the shortest
      augmenting path search, maintaining dual potentials ``u`` (rows) and ``v``
      (columns) such that ``costs[i-1][j-1] - u[i] - v[j] >= 0``.
    """
    row_count = len(weights)
    column_count = len(weights[0]) if row_count else 0
    size = max(row_count, column_count)
    if size == 0:
        return []

    costs = [
        [
            -weights[row][col] if row < row_count and col < column_count else 0.0
            for col in range(size)
        ]
        for row in range(size)
    ]
    row_potential = [0.0] * (size + 1)
    col_potential = [0.0] * (size + 1)
    assigned_row = [0] * (size + 1)  # assigned_row[j] = row matched to column j
    prev_col = [0] * (size + 1)

    for row in range(1, size + 1):
        assigned_row[0] = row
        cur_col = 0
        min_slack = [float("inf")] * (size + 1)
        visited = [False] * (size + 1)

        # Find shortest augmenting path from `row` to an unmatched column.
        while True:
            visited[cur_col] = True
            cur_row = assigned_row[cur_col]
            delta = float("inf")
            next_col = 0

            for col in range(1, size + 1):
                if visited[col]:
                    continue
                reduced_cost = (
                    costs[cur_row - 1][col - 1] - row_potential[cur_row] - col_potential[col]
                )
                if reduced_cost < min_slack[col]:
                    min_slack[col] = reduced_cost
                    prev_col[col] = cur_col
                if min_slack[col] < delta:
                    delta = min_slack[col]
                    next_col = col

            # Update dual potentials to introduce at least one new zero-slack edge.
            for col in range(size + 1):
                if visited[col]:
                    row_potential[assigned_row[col]] += delta
                    col_potential[col] -= delta
                else:
                    min_slack[col] -= delta

            cur_col = next_col
            if assigned_row[cur_col] == 0:
                break

        # Flip edges along the augmenting path back to column 0.
        while cur_col != 0:
            previous = prev_col[cur_col]
            assigned_row[cur_col] = assigned_row[previous]
            cur_col = previous

    assignments: list[tuple[int, int]] = []
    for col in range(1, size + 1):
        row_idx = assigned_row[col] - 1
        col_idx = col - 1
        if row_idx < row_count and col_idx < column_count:
            assignments.append((row_idx, col_idx))
    return assignments


def _match_detections(
    ground_truth: Sequence[MotDetection],
    predictions: Sequence[MotDetection],
    iou_threshold: float,
) -> list[tuple[int, int]]:
    """Globally match same-class GT and predicted boxes with IoU >= ``iou_threshold``.

    Adding ``match_reward = min(|GT|, |Pred|) + 1`` guarantees the assignment first
    maximizes total matched pairs and breaks ties by higher total IoU.
    """
    if not ground_truth or not predictions:
        return []
    gt_count = len(ground_truth)
    pred_count = len(predictions)
    match_reward = min(gt_count, pred_count) + 1.0

    weights = [[0.0] * pred_count for _ in range(gt_count)]
    for gt_idx, gt in enumerate(ground_truth):
        for pred_idx, pred in enumerate(predictions):
            overlap = _iou(gt.box, pred.box)
            if gt.class_id == pred.class_id and overlap >= iou_threshold:
                weights[gt_idx][pred_idx] = match_reward + overlap

    return [(row, col) for row, col in _maximum_weight_assignment(weights) if weights[row][col] > 0]


def _id_true_positives(
    identity_matches: dict[tuple[tuple[str, int], tuple[str, int]], int],
    gt_identities: Sequence[tuple[str, int]],
    pred_identities: Sequence[tuple[str, int]],
) -> int:
    """Compute optimal global IDTP across all GT and predicted track identities (for IDF1)."""
    if not gt_identities or not pred_identities:
        return 0
    weights = [
        [identity_matches.get((gt_id, pred_id), 0) for pred_id in pred_identities]
        for gt_id in gt_identities
    ]
    return sum(weights[row][col] for row, col in _maximum_weight_assignment(weights))


def _reset_tracker_state(model: Any) -> None:
    """Reset Ultralytics persistent tracker state between independent video sequences."""
    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        for sequence_tracker in getattr(predictor, "trackers", []):
            sequence_tracker.reset()


def evaluate_mot_sequences(
    model: Any,
    dataset_root: Path,
    *,
    tracker: str,
    imgsz: int | tuple[int, int],
    device: str,
    conf: float,
    iou: float,
    match_iou: float = 0.5,
) -> dict[str, Any]:
    """Run persistent tracking across every sequence in ``dataset_root`` and compute MOTA & IDF1.

    Metrics returned:
    - **MOTA** = ``1 - (FN + FP + IDSW) / GT`` (sensitive to detection FPs, misses, and switches).
    - **IDF1** = ``2 * IDTP / (2 * IDTP + IDFP + IDFN)`` (measures long-term ID consistency).
    """
    sequences = discover_mot_sequences(dataset_root)
    true_positives = false_positives = false_negatives = id_switches = 0
    total_gt = total_predictions = frame_count = 0
    last_prediction_by_gt: dict[tuple[str, int], int] = {}
    identity_matches: dict[tuple[tuple[str, int], tuple[str, int]], int] = {}
    gt_identities = set()
    pred_identities = set()

    for sequence in sequences:
        annotations = read_mot_annotations(sequence.annotations)
        image_paths = sorted(
            (p for p in sequence.frames_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
            key=_frame_sort_key,
        )
        frames_by_name = {
            path.name: _frame_number(path, ordinal)
            for ordinal, path in enumerate(image_paths, start=1)
        }
        missing = set(annotations) - set(frames_by_name.values())
        if missing:
            sample = ", ".join(map(str, sorted(missing)[:5]))
            raise ValueError(
                f"Ground-truth annotations reference missing frames in '{sequence.name}': {sample}"
            )

        _reset_tracker_state(model)
        processed = 0

        for image_path in image_paths:
            results = model.track(
                source=str(image_path),
                persist=True,
                tracker=tracker,
                imgsz=imgsz,
                device=device,
                conf=conf,
                iou=iou,
                verbose=False,
                save=False,
            )
            if not results:
                raise ValueError(f"Tracker returned no result for frame '{image_path}'")

            for result in results:
                result_name = Path(str(result.path)).name
                if result_name not in frames_by_name:
                    raise ValueError(
                        f"Tracker returned unexpected frame '{result_name}' for '{sequence.name}'"
                    )
                frame_number = frames_by_name[result_name]
                gt = annotations.get(frame_number, [])
                preds = _prediction_detections(result)
                matches = _match_detections(gt, preds, match_iou)

                frame_count += 1
                processed += 1
                total_gt += len(gt)
                total_predictions += len(preds)
                true_positives += len(matches)
                false_negatives += len(gt) - len(matches)
                false_positives += len(preds) - len(matches)

                for gt_idx, pred_idx in matches:
                    gt_tid = gt[gt_idx].track_id
                    pred_tid = preds[pred_idx].track_id
                    if gt_tid is None or pred_tid is None:
                        continue
                    gt_identity = (sequence.name, gt_tid)
                    pred_identity = (sequence.name, pred_tid)
                    gt_identities.add(gt_identity)
                    pred_identities.add(pred_identity)
                    identity_matches[(gt_identity, pred_identity)] = (
                        identity_matches.get((gt_identity, pred_identity), 0) + 1
                    )
                    previous = last_prediction_by_gt.get(gt_identity)
                    if previous is not None and previous != pred_tid:
                        id_switches += 1
                    last_prediction_by_gt[gt_identity] = pred_tid

        if processed != len(image_paths):
            raise ValueError(
                f"Tracker processed {processed} of {len(image_paths)} frames in '{sequence.name}'"
            )

    id_tp = _id_true_positives(identity_matches, sorted(gt_identities), sorted(pred_identities))
    id_fp = total_predictions - id_tp
    id_fn = total_gt - id_tp
    id_denom = 2 * id_tp + id_fp + id_fn

    return {
        "status": "evaluated",
        "sequences": len(sequences),
        "frames": frame_count,
        "ground_truth_detections": total_gt,
        "predicted_detections": total_predictions,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "id_switches": id_switches,
        "mota": 1.0 - (false_negatives + false_positives + id_switches) / total_gt
        if total_gt
        else None,
        "id_true_positives": id_tp,
        "id_false_positives": id_fp,
        "id_false_negatives": id_fn,
        "idf1": 2.0 * id_tp / id_denom if id_denom else None,
        "match_iou_threshold": match_iou,
        "tracking_conf": conf,
    }
