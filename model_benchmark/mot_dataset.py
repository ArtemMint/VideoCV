"""Local VisDrone-MOT ZIP archive extraction and layout verification."""

from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from .config import PROJECT_ROOT
from .mot import IMAGE_SUFFIXES, discover_mot_sequences

VISDRONE_MOT_VAL_PAGE = "https://drive.google.com/file/d/1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu/view"
VISDRONE_MOT_ROOT = PROJECT_ROOT / "datasets" / "VisDrone-MOT"


def _safe_archive_member(name: str) -> PurePosixPath:
    """Reject absolute paths, empty paths, or ``..`` traversal inside ZIP entries."""
    member = PurePosixPath(name)
    if member.is_absolute() or ".." in member.parts or not member.parts:
        raise ValueError(f"Unsafe path in VisDrone-MOT archive: {name}")
    return member


def _count_frames(sequences) -> int:
    """Count total image files across discovered MOT sequences."""
    return sum(
        sum(1 for path in seq.frames_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
        for seq in sequences
    )


def prepare_visdrone_mot(
    archive_path: Path | None = None,
    dataset_root: Path = VISDRONE_MOT_ROOT,
) -> dict[str, object]:
    """Verify an existing VisDrone-MOT directory or safely extract a local ZIP archive.

    Atomic extraction writes to a sibling temporary directory first and moves
    only after ``sequences/`` and ``annotations/`` are validated, preventing
    half-extracted folders on error.
    """
    dataset_root = Path(dataset_root).expanduser().resolve()
    if dataset_root.exists():
        try:
            sequences = discover_mot_sequences(dataset_root)
        except ValueError as exc:
            raise FileExistsError(
                f"VisDrone-MOT dataset directory exists but is incomplete: {dataset_root}. "
                "Move or repair it before preparing the dataset again."
            ) from exc
        return {
            "dataset_root": str(dataset_root),
            "sequences": len(sequences),
            "frames": _count_frames(sequences),
            "prepared": False,
        }

    if archive_path is None:
        raise RuntimeError(
            "VisDrone-MOT is not present on disk. Download VisDrone2019-MOT-val.zip from "
            f"{VISDRONE_MOT_VAL_PAGE} and run: "
            "python -m model_benchmark.cli prepare-visdrone-mot --archive <path.zip>"
        )

    archive = Path(archive_path).expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"VisDrone-MOT archive does not exist: {archive}")
    if not zipfile.is_zipfile(archive):
        raise ValueError("VisDrone-MOT archive is not a valid ZIP file")

    dataset_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".visdrone-mot-", dir=str(dataset_root.parent)
    ) as temporary_dir:
        extracted_root = Path(temporary_dir) / "extracted"
        extracted_root.mkdir()

        with zipfile.ZipFile(archive) as archive_file:
            for entry in archive_file.infolist():
                member = _safe_archive_member(entry.filename)
                mode = entry.external_attr >> 16
                if mode & 0o170000 == 0o120000:
                    raise ValueError("Symbolic links are not allowed in VisDrone-MOT archive")
                destination = extracted_root.joinpath(*member.parts)
                if entry.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive_file.open(entry) as source, destination.open("wb") as target:
                    while chunk := source.read(1024 * 1024):
                        target.write(chunk)

        sequences = discover_mot_sequences(extracted_root)
        layout_roots = {
            seq.annotations.parent.parent
            for seq in sequences
            if seq.annotations.parent.name == "annotations"
            and seq.frames_dir.parent.name == "sequences"
            and seq.frames_dir.parent.parent == seq.annotations.parent.parent
        }
        if len(layout_roots) != 1:
            raise ValueError(
                "VisDrone-MOT archive must contain matching sequences/ and annotations/ directories"
            )
        prepared_root = next(iter(layout_roots))
        if not (prepared_root / "sequences").is_dir():
            raise ValueError("VisDrone-MOT archive is missing its sequences directory")

        os.replace(prepared_root, dataset_root)
        sequences = discover_mot_sequences(dataset_root)

    return {
        "dataset_root": str(dataset_root),
        "sequences": len(sequences),
        "frames": _count_frames(sequences),
        "prepared": True,
    }
