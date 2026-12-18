"""Train YOLO11s-seg on a prepared YOLO-format dataset, with checkpoint and resume.

Safe to run repeatedly:
  * no checkpoint         -> fresh run
  * unfinished checkpoint -> resumes from last.pt
  * finished run          -> does nothing and reports where best.pt is

Usage:
  python train.py --data path/to/data.yaml
  python train.py --data /kaggle/working/data.yaml --project /kaggle/working/runs \
                  --export models/best.pt --prune
  python train.py --data data.yaml --epochs 2 --name smoke        # quick smoke test

The dataset (data.yaml, images/, labels/) is produced by the data-preparation
section of notebook.ipynb.
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
from pathlib import Path

os.environ.setdefault("WANDB_DISABLED", "true")   # must be set before importing ultralytics

import torch
from tqdm.auto import tqdm
import ultralytics.utils as uu
from ultralytics import YOLO

log = logging.getLogger("train")

# Settings of the final model (unchanged from the run that produced the results)
FIXED_ARGS = dict(cos_lr=True, close_mosaic=10, save_period=10)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def quiet_ultralytics(on: bool) -> None:
    """Silence (or restore) Ultralytics' own console output."""
    uu.VERBOSE = not on
    uu.LOGGER.setLevel(logging.ERROR if on else logging.INFO)


def restore_last_checkpoint(last: Path, name: str, restore_dir: Path | None) -> None:
    """If the output folder was wiped, copy last.pt back from a previous run's files."""
    if last.exists() or restore_dir is None:
        return
    found = sorted(restore_dir.glob(f"**/{name}/weights/last.pt"))
    if found:
        last.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(found[0], last)
        log.info("restored checkpoint from %s", found[0])


def checkpoint_is_finished(path: Path) -> bool:
    """A completed run has its optimizer state stripped; resuming it would fail."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        return ckpt.get("optimizer") is None or ckpt.get("epoch") == -1
    except Exception:           # unreadable: let Ultralytics report the real problem
        return False


def prune_snapshots(run_dir: Path) -> int:
    """Delete the numbered epoch*.pt snapshots; best.pt and last.pt are kept."""
    removed = 0
    for p in (run_dir / "weights").glob("epoch*.pt"):
        p.unlink()
        removed += 1
    return removed


class EpochProgress:
    """One progress line per epoch with the mask metrics."""

    def __init__(self) -> None:
        self.bar: tqdm | None = None

    def on_train_start(self, trainer) -> None:
        self.bar = tqdm(total=trainer.epochs, initial=trainer.start_epoch,
                        desc="Training", unit="epoch")

    def on_fit_epoch_end(self, trainer) -> None:      # runs after each epoch's validation
        m = trainer.metrics
        self.bar.set_postfix({
            "mP": f"{m.get('metrics/precision(M)', 0):.3f}",
            "mR": f"{m.get('metrics/recall(M)', 0):.3f}",
            "mAP50": f"{m.get('metrics/mAP50(M)', 0):.3f}",
            "mAP50-95": f"{m.get('metrics/mAP50-95(M)', 0):.3f}",
        })
        self.bar.update(1)

    def close(self, trainer=None) -> None:
        if self.bar is not None:
            self.bar.close()
            self.bar = None

    def register(self, model: YOLO) -> None:
        model.add_callback("on_train_start", self.on_train_start)
        model.add_callback("on_fit_epoch_end", self.on_fit_epoch_end)
        model.add_callback("on_train_end", self.close)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(
    data: str | Path,
    project: str | Path = "runs",
    name: str = "taco6_s_1024",
    base_model: str = "yolo11s-seg.pt",
    epochs: int = 100,
    patience: int = 25,
    imgsz: int = 1024,
    batch: int = 8,
    workers: int = 2,
    device: int | str = 0,
    restore_dir: str | Path | None = None,
    export_to: str | Path | None = None,
) -> Path:
    """Train (or resume) and return the path of best.pt."""
    data, project = Path(data), Path(project).resolve()
    if not data.exists():
        raise FileNotFoundError(f"data.yaml not found: {data}")
    if str(device) != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("No GPU found. Turn on a GPU, or pass --device cpu (very slow).")

    run_dir = project / name
    last, best = run_dir / "weights" / "last.pt", run_dir / "weights" / "best.pt"
    restore_last_checkpoint(last, name, Path(restore_dir) if restore_dir else None)

    resuming = last.exists()
    if resuming and checkpoint_is_finished(last):
        log.info("Run '%s' is already finished. Nothing to train. best.pt: %s", name, best)
    else:
        progress = EpochProgress()
        quiet_ultralytics(True)
        try:
            model = YOLO(str(last) if resuming else base_model)
            progress.register(model)
            if resuming:
                log.info("Resuming from %s", last)
                model.train(resume=True)          # all settings are reloaded from the checkpoint
            else:
                log.info("Starting a fresh run: %s", name)
                model.train(
                    data=str(data), epochs=epochs, patience=patience, imgsz=imgsz,
                    batch=batch, workers=workers, device=device,
                    project=str(project), name=name, exist_ok=True,
                    verbose=False, plots=True, **FIXED_ARGS,
                )
        finally:
            progress.close()
            quiet_ultralytics(False)

    if export_to is not None:
        if not best.exists():
            raise FileNotFoundError(f"best.pt not found at {best}")
        export_to = Path(export_to)
        export_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, export_to)
        log.info("copied best weights to %s", export_to)
    return best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="path to data.yaml")
    p.add_argument("--project", default="runs", help="folder for training runs")
    p.add_argument("--name", default="taco6_s_1024", help="run name")
    p.add_argument("--base-model", default="yolo11s-seg.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="0", help="GPU index or 'cpu'")
    p.add_argument("--restore-dir", help="folder to search for last.pt if the run folder is empty")
    p.add_argument("--export", help="copy best.pt here when done, e.g. models/best.pt")
    p.add_argument("--prune", action="store_true", help="delete epoch*.pt snapshots afterwards")
    ns = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    device = ns.device if ns.device == "cpu" else int(ns.device)
    best = train(ns.data, ns.project, ns.name, ns.base_model, ns.epochs, ns.patience,
                 ns.imgsz, ns.batch, ns.workers, device, ns.restore_dir, ns.export)
    if ns.prune:
        log.info("removed %d snapshot files", prune_snapshots(best.parent.parent))
    log.info("best weights: %s", best)


if __name__ == "__main__":
    main()