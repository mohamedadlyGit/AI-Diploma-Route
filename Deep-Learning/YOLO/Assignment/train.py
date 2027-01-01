"""Train a detector from the assignment directory, or resume an interrupted run."""

import argparse
import os
from getpass import getpass
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import torch
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
WEIGHTS = ROOT / "yolov8n.pt"
DATASETS = {
    "fire": ("gfo-fc1de", "fire-and-smoke-detector-yykya", 14, "fire-14"),
    "ocean": ("neural-ocean", "neural_ocean", 3, "ocean-3"),
}
SETTINGS = {
    "fire": dict(name="fire_smoke", epochs=50, imgsz=640, batch=16),
    "ocean": dict(name="neural_ocean", epochs=60, imgsz=832, batch=16,
                  optimizer="AdamW", lr0=0.001),
}


def get_dataset(workspace, project, version, folder):
    """Reuse an extracted dataset, unpack the bundled export, or fetch it from Roboflow."""
    root = ROOT / "datasets" / folder
    config = root / "data.yaml"
    archive = root / "export.zip"
    print(f"Roboflow: {workspace}/{project}, version {version}")
    if not config.exists():
        if archive.exists():
            if not is_zipfile(archive):
                raise ValueError(f"Missing Git LFS data for {folder}. Run git lfs pull first.")
            with ZipFile(archive) as dataset:
                dataset.extractall(root)
        else:
            from roboflow import Roboflow

            key = os.getenv("ROBOFLOW_API_KEY") or getpass("Roboflow API key: ")
            rf = Roboflow(api_key=key)
            source = rf.workspace(workspace).project(project)
            source.version(version).download("yolov8", location=str(root))

    data = check_det_dataset(str(config), autodownload=False)
    print("Location:", root.relative_to(ROOT))
    print("Classes:", data["names"])
    for split in ("train", "val", "test"):
        count = len(list(Path(data[split]).glob("*.jpg")))
        if not count:
            raise ValueError(f"Missing {split} images in {folder}")
        print(f"{split}: {count} images")
    return config, data


def train_detector(config, *, name, epochs, imgsz, batch, device, workers=2,
                   optimizer="auto", lr0=0.01, project=RUNS):
    """Keep completed runs intact and continue partial runs from last.pt."""
    directory = project / name
    latest = directory / "weights" / "last.pt"
    best = directory / "weights" / "best.pt"
    if latest.exists():
        model = YOLO(latest)
        if model.ckpt.get("optimizer") is None or model.ckpt.get("epoch", -1) < 0:
            if not (best.exists() and (directory / "results.csv").exists()):
                raise FileNotFoundError(f"Incomplete output in {directory}. Use a new project.")
            print(f"Using completed run: {name}")
            return directory
        print("Resuming from epoch", model.ckpt["epoch"] + 2)
        model.train(resume=True, data=str(config), save_dir=str(directory),
                    workers=workers, device=device, plots=True)
    else:
        if best.exists() or (directory / "results.csv").exists():
            raise FileExistsError(f"Missing last.pt in {directory}. Use a new project.")
        model = YOLO(str(WEIGHTS) if WEIGHTS.exists() else WEIGHTS.name)
        model.train(data=str(config), epochs=epochs, imgsz=imgsz, batch=batch,
                    optimizer=optimizer, lr0=lr0, patience=10, device=device,
                    workers=workers, project=str(project), name=name,
                    exist_ok=True, plots=True)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["fire", "ocean", "both"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--project", type=Path, default=RUNS,
                        help="Choose a new output directory to train from scratch.")
    args = parser.parse_args()
    for task in (DATASETS if args.task == "both" else [args.task]):
        config, _ = get_dataset(*DATASETS[task])
        directory = train_detector(config, **SETTINGS[task], device=args.device,
                                   workers=args.workers, project=args.project.resolve())
        print("Weights:", directory / "weights")


if __name__ == "__main__":
    main()
