# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║            NABATECH — PRODUCTION DATA PIPELINE v2.0                        ║
# ║            Senior Data Engineer: Agricultural AI System                    ║
# ║                                                                            ║
# ║  Pipeline Stages:                                                          ║
# ║    1. Environment Setup & Drive Mount                                      ║
# ║    2. Kaggle Authentication                                                ║
# ║    3. Dataset Download & Extraction                                        ║
# ║    4. Image Validation & Corruption Purge                                  ║
# ║    5. Label Normalization                                                  ║
# ║    6. Dataset Merge & Train/Val Split                                      ║
# ║    7. Class Manifest Generation                                            ║
# ║    8. ★ NEW: SSD-Ready ZIP Archival to Drive                              ║
# ║                                                                            ║
# ║  Target Model   : EfficientNetB4 (380×380)                                ║
# ║  Runtime        : Google Colab (GPU)                                       ║
# ║  Storage        : Google Drive (persistent across sessions)                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── Standard Library ──────────────────────────────────────────────────────────
import os
import re
import sys
import json
import math
import shutil
import random
import logging
import zipfile
import subprocess
import traceback
from io import BytesIO
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

# ── Third-Party (pre-installed in Colab) ──────────────────────────────────────
from PIL import Image, UnidentifiedImageError
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# § 0 ── PIPELINE CONFIGURATION
#        All tuneable constants live here. Adjust before running.
# ══════════════════════════════════════════════════════════════════════════════

class Config:
    """Central configuration. Edit values here — nowhere else."""

    # ── Paths ─────────────────────────────────────────────────────────────────
    DRIVE_ROOT      : Path = Path("/content/drive/MyDrive/Nabatech")
    DATA_DIR        : Path = DRIVE_ROOT / "data"
    RAW_DIR         : Path = DATA_DIR  / "raw"
    PROCESSED_DIR   : Path = DATA_DIR  / "processed"
    CHECKPOINTS_DIR : Path = DRIVE_ROOT / "checkpoints"
    LOGS_DIR        : Path = DRIVE_ROOT / "logs"
    KAGGLE_SRC      : Path = DRIVE_ROOT / "kaggle.json"        # persistent location
    KAGGLE_DEST     : Path = Path.home() / ".config" / "kaggle" / "kaggle.json"
    MANIFEST_PATH   : Path = DRIVE_ROOT / "class_manifest.json"
    LOG_FILE        : Path = DRIVE_ROOT / "pipeline.log"

    # ── Stage 8: ZIP output path (on Drive, ready for SSD extraction) ─────────
    # This single file is everything Cell 2 needs. It contains:
    #   Nabatech_Clean_Data/train/<class>/*.jpg
    #   Nabatech_Clean_Data/val/<class>/*.jpg
    ZIP_OUTPUT_PATH : Path = DRIVE_ROOT / "Nabatech_Clean_Data.zip"
    # Internal root folder name inside the zip archive
    ZIP_INNER_ROOT  : str  = "Nabatech_Clean_Data"

    # ── Datasets to acquire ───────────────────────────────────────────────────
    # Each entry: id (Kaggle slug), local name, is_competition flag
    DATASETS: list[dict] = [
        {
            "id"            : "vipoooool/new-plant-diseases-dataset",
            "name"          : "PlantVillage",
            "is_competition": False,
            # Sub-paths inside the extracted zip that contain class folders.
            # Provide multiple in case the zip layout differs across versions.
            "search_roots"  : [
                "New Plant Diseases Dataset(Augmented)/train",
                "New Plant Diseases Dataset(Augmented)/valid",
                "train",
                "valid",
            ],
        },
        {
            "id"            : "nirmalsankalana/plant-doc-original-dataset",
            "name"          : "PlantDoc",
            "is_competition": False,
            "search_roots"  : [
                "train",
                "test",
                "PlantDoc-Dataset/train",
                "PlantDoc-Dataset/test",
                "",
            ],
        },
    ]

    # ── Split & Quality ───────────────────────────────────────────────────────
    VAL_SPLIT       : float = 0.15     # 15 % validation
    MIN_PER_CLASS   : int   = 30       # classes with fewer images are skipped
    RANDOM_SEED     : int   = 42

    # ── Image validation ──────────────────────────────────────────────────────
    VALID_EXTENSIONS: frozenset = frozenset({
        ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"
    })
    # Minimum acceptable pixel dimension (avoids 1×1 placeholder images)
    MIN_DIMENSION   : int = 10
    # Worker threads for parallel validation (Drive I/O bound, not CPU bound)
    VALIDATION_WORKERS: int = 8

    # ── Non-class folder names to ignore during tree walking ──────────────────
    IGNORE_DIRS: frozenset = frozenset({
        "train", "val", "valid", "validation", "test",
        "images", "data", "raw", "processed", "augmented",
        "__pycache__", ".ipynb_checkpoints",
    })


# ══════════════════════════════════════════════════════════════════════════════
# § 1 ── LOGGING SETUP
#        Writes simultaneously to stdout (coloured) and the Drive log file.
# ══════════════════════════════════════════════════════════════════════════════

class _ColouringFormatter(logging.Formatter):
    """Adds ANSI colours to log levels for Colab's notebook output."""
    COLOURS = {
        logging.DEBUG   : "\033[37m",    # white
        logging.INFO    : "\033[36m",    # cyan
        logging.WARNING : "\033[33m",    # yellow
        logging.ERROR   : "\033[31m",    # red
        logging.CRITICAL: "\033[1;31m",  # bold red
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        colour  = self.COLOURS.get(record.levelno, self.RESET)
        message = super().format(record)
        return f"{colour}{message}{self.RESET}"


def setup_logger(log_file: Path) -> logging.Logger:
    """
    Initialises and returns the module-level logger.
    A file handler writes plain text; a stream handler writes coloured text.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("nabatech")
    logger.setLevel(logging.DEBUG)

    if logger.handlers:          # Prevent duplicate handlers on re-runs
        logger.handlers.clear()

    fmt     = "%(asctime)s | %(levelname)-8s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    # ── File handler (plain) ──────────────────────────────────────────────────
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(fmt, datefmt))

    # ── Stream handler (coloured, Colab stdout) ───────────────────────────────
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(_ColouringFormatter(fmt, datefmt))

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# ══════════════════════════════════════════════════════════════════════════════
# § 2 ── ENVIRONMENT SETUP
# ══════════════════════════════════════════════════════════════════════════════

def mount_drive(logger: logging.Logger) -> None:
    """
    Mounts Google Drive. Safe to call if already mounted
    (force_remount=False skips re-mounting).
    """
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        logger.info("Google Drive mounted at /content/drive")
    except ModuleNotFoundError:
        logger.warning(
            "google.colab not available — assuming Drive is already mounted "
            "or running outside Colab."
        )
    except Exception as exc:
        logger.critical(f"Drive mount failed: {exc}")
        raise


def create_folder_structure(cfg: Config, logger: logging.Logger) -> None:
    """
    Creates every required directory. Idempotent — safe to run each session.
    """
    dirs = [
        cfg.RAW_DIR,
        cfg.PROCESSED_DIR / "train",
        cfg.PROCESSED_DIR / "val",
        cfg.CHECKPOINTS_DIR,
        cfg.LOGS_DIR,
    ]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)

    logger.info("Folder structure verified / created:")
    logger.info(f"  📁 {cfg.DRIVE_ROOT}")
    logger.info(f"  ├── 📁 data/raw          ← downloaded zips + extracts")
    logger.info(f"  ├── 📁 data/processed    ← canonical merged dataset")
    logger.info(f"  ├── 📁 checkpoints       ← Keras model saves")
    logger.info(f"  └── 📁 logs              ← TensorBoard + pipeline log")


# ══════════════════════════════════════════════════════════════════════════════
# § 3 ── KAGGLE AUTHENTICATION
# ══════════════════════════════════════════════════════════════════════════════

def setup_kaggle(cfg: Config, logger: logging.Logger) -> None:
    """
    Copies kaggle.json from its persistent Drive location to the path the
    Kaggle CLI expects. Installs the kaggle package if absent.

    Lookup order:
        1. cfg.KAGGLE_SRC  → Drive (survives session resets)
        2. /content/kaggle.json → manually uploaded this session
    """
    COLAB_UPLOAD = Path("/content/kaggle.json")
    cfg.KAGGLE_DEST.parent.mkdir(parents=True, exist_ok=True)

    if cfg.KAGGLE_SRC.exists():
        shutil.copy(cfg.KAGGLE_SRC, cfg.KAGGLE_DEST)
        logger.info(f"Kaggle credentials loaded from Drive ({cfg.KAGGLE_SRC})")

    elif COLAB_UPLOAD.exists():
        shutil.copy(COLAB_UPLOAD, cfg.KAGGLE_DEST)
        shutil.copy(COLAB_UPLOAD, cfg.KAGGLE_SRC)
        logger.info("Kaggle credentials loaded from upload & mirrored to Drive.")

    else:
        msg = (
            "kaggle.json not found.\n"
            f"  Option A (recommended): Place it at {cfg.KAGGLE_SRC} on Drive.\n"
            "  Option B: Upload via the Colab sidebar (Files → Upload)."
        )
        logger.critical(msg)
        raise FileNotFoundError(msg)

    cfg.KAGGLE_DEST.chmod(0o600)

    try:
        import kaggle  # noqa: F401
    except ImportError:
        logger.info("Installing kaggle package...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "kaggle"],
            check=True
        )

    logger.info("Kaggle authentication ready.")


# ══════════════════════════════════════════════════════════════════════════════
# § 4 ── DATASET DOWNLOAD & EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def _run_kaggle_download(
    dataset_id    : str,
    dest_dir      : Path,
    is_competition: bool,
    logger        : logging.Logger,
) -> None:
    """Runs the Kaggle CLI as a subprocess."""
    dest_dir.mkdir(parents=True, exist_ok=True)

    if is_competition:
        slug = dataset_id.split("/")[-1]
        cmd  = ["kaggle", "competitions", "download",
                "-c", slug, "-p", str(dest_dir)]
    else:
        cmd = ["kaggle", "datasets", "download",
               "-d", dataset_id, "-p", str(dest_dir), "--force"]

    logger.debug(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(result.stderr.strip())
        raise subprocess.CalledProcessError(result.returncode, cmd, result.stderr)


def _extract_zip(zip_path: Path, dest_dir: Path, logger: logging.Logger) -> None:
    """Extracts a zip archive with progress logging. Deletes the zip after."""
    logger.info(f"Extracting {zip_path.name} → {dest_dir} ...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            total   = len(members)
            for i, member in enumerate(members, 1):
                zf.extract(member, dest_dir)
                if i % max(1, total // 10) == 0:
                    logger.debug(f"  Extraction progress: {int(i/total*100)}%")
        logger.info(f"  ✓ Extracted {total} files.")
        zip_path.unlink()
        logger.debug(f"  Deleted zip: {zip_path.name}")
    except zipfile.BadZipFile as exc:
        logger.error(f"Bad zip file {zip_path}: {exc}")
        raise


def download_datasets(cfg: Config, logger: logging.Logger) -> dict[str, Path]:
    """Downloads and extracts all configured datasets."""
    extraction_roots: dict[str, Path] = {}

    for ds in cfg.DATASETS:
        name : str  = ds["name"]
        ds_id: str  = ds["id"]
        dest : Path = cfg.RAW_DIR / name

        logger.info(f"\n{'─'*60}")
        logger.info(f"  Dataset : {name}  |  Kaggle: {ds_id}")

        already_extracted = dest.exists() and any(
            f.suffix.lower() in cfg.VALID_EXTENSIONS
            for f in dest.rglob("*") if f.is_file()
        )
        if already_extracted:
            logger.info(f"  ⏭️  Already extracted — skipping download.")
            extraction_roots[name] = dest
            continue

        try:
            logger.info("  ⬇️  Downloading via Kaggle API ...")
            _run_kaggle_download(ds_id, dest, ds.get("is_competition", False), logger)
        except Exception as exc:
            logger.error(f"  Download failed for {name}: {exc}")
            logger.warning("  This dataset will be skipped in the merge step.")
            continue

        zips = sorted(dest.glob("*.zip"))
        if not zips:
            logger.warning(f"  No .zip found in {dest} — may already be extracted.")
        else:
            for zp in zips:
                try:
                    _extract_zip(zp, dest, logger)
                except Exception as exc:
                    logger.error(f"  Extraction error for {zp.name}: {exc}")

        extraction_roots[name] = dest

    logger.info(f"\n{'─'*60}")
    logger.info("All download tasks complete.")
    return extraction_roots


# ══════════════════════════════════════════════════════════════════════════════
# § 5 ── IMAGE VALIDATION & CORRUPTION PURGE
# ══════════════════════════════════════════════════════════════════════════════

def _is_image_valid(path: Path, min_dim: int) -> tuple[Path, bool, str]:
    """
    Validates a single image file via three-layer checking:
        1. Zero-byte guard
        2. PIL verify() — detects truncation and header corruption
        3. Full pixel decode via load() — catches partial corruption
        4. Minimum dimension check
    """
    try:
        if path.stat().st_size == 0:
            return (path, False, "zero-byte file")
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            w, h = img.size
            if w < min_dim or h < min_dim:
                return (path, False, f"too small ({w}×{h})")
            img.load()
        return (path, True, "")
    except (UnidentifiedImageError, OSError, SyntaxError, Exception) as exc:
        return (path, False, str(exc)[:120])


def validate_and_purge(
    search_roots: list[Path],
    cfg         : Config,
    logger      : logging.Logger,
) -> dict[str, int]:
    """
    Scans all images under every search_root in parallel using
    ThreadPoolExecutor (I/O-bound — threading beats multiprocessing here).
    Corrupted / invalid files are deleted in-place before the merge step.
    """
    all_paths: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in cfg.VALID_EXTENSIONS:
                all_paths.append(p)

    total = len(all_paths)
    logger.info(f"\nValidating {total:,} images across {len(search_roots)} source(s)...")

    valid_count   = 0
    deleted_count = 0
    error_log: list[tuple[str, str]] = []
    chunk    = max(1, total // 20)
    reported = 0

    with ThreadPoolExecutor(max_workers=cfg.VALIDATION_WORKERS) as pool:
        futures = {
            pool.submit(_is_image_valid, p, cfg.MIN_DIMENSION): p
            for p in all_paths
        }
        for i, future in enumerate(as_completed(futures), 1):
            path, ok, reason = future.result()
            if ok:
                valid_count += 1
            else:
                deleted_count += 1
                error_log.append((str(path), reason))
                try:
                    path.unlink()
                except OSError as rm_err:
                    logger.warning(f"  Could not delete {path.name}: {rm_err}")

            if i - reported >= chunk:
                pct      = int(i / total * 100)
                reported = i
                logger.info(
                    f"  Validation: {pct}% done | "
                    f"valid={valid_count:,} | corrupted={deleted_count}"
                )

    if error_log:
        report_path = cfg.DRIVE_ROOT / "corruption_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"Corruption report — {datetime.now().isoformat()}\n")
            f.write(f"Total scanned : {total}\nDeleted       : {deleted_count}\n\n")
            for fpath, reason in error_log:
                f.write(f"[{reason}] {fpath}\n")
        logger.warning(f"  Corruption report saved → {report_path}")

    stats = {"scanned": total, "valid": valid_count, "deleted": deleted_count}
    logger.info(
        f"Validation complete | Scanned: {total:,} | "
        f"Valid: {valid_count:,} | Purged: {deleted_count}"
    )
    return stats


# ══════════════════════════════════════════════════════════════════════════════
# § 6 ── LABEL NORMALISATION
# ══════════════════════════════════════════════════════════════════════════════

LABEL_ALIASES: dict[str, str] = {
    # ── Healthy variants ──────────────────────────────────────────────────────
    "tomato_healthy"                                    : "tomato_healthy",
    "tomato_health"                                     : "tomato_healthy",
    "healthy_tomato"                                    : "tomato_healthy",
    "apple_healthy"                                     : "apple_healthy",
    "apple_health"                                      : "apple_healthy",
    "corn_maize_healthy"                                : "corn_healthy",
    "corn_healthy"                                      : "corn_healthy",
    "grape_healthy"                                     : "grape_healthy",
    "pepper_bell_healthy"                               : "pepper_bell_healthy",
    "potato_healthy"                                    : "potato_healthy",
    "strawberry_healthy"                                : "strawberry_healthy",
    "cherry_healthy"                                    : "cherry_healthy",
    "cherry_including_sour_healthy"                     : "cherry_healthy",
    "peach_healthy"                                     : "peach_healthy",
    "soybean_healthy"                                   : "soybean_healthy",
    "raspberry_healthy"                                 : "raspberry_healthy",
    "blueberry_healthy"                                 : "blueberry_healthy",
    # ── Tomato diseases ───────────────────────────────────────────────────────
    "tomato_early_blight"                               : "tomato_early_blight",
    "tomato_late_blight"                                : "tomato_late_blight",
    "tomato_leaf_mold"                                  : "tomato_leaf_mold",
    "tomato_septoria_leaf_spot"                         : "tomato_septoria_leaf_spot",
    "tomato_spider_mites_two_spotted_spider_mite"       : "tomato_spider_mites",
    "tomato_two_spotted_spider_mite"                    : "tomato_spider_mites",
    "tomato_target_spot"                                : "tomato_target_spot",
    "tomato_tomato_yellow_leaf_curl_virus"              : "tomato_yellow_leaf_curl_virus",
    "tomato_yellow_leaf_curl_virus"                     : "tomato_yellow_leaf_curl_virus",
    "tomato_tomato_mosaic_virus"                        : "tomato_mosaic_virus",
    "tomato_mosaic_virus"                               : "tomato_mosaic_virus",
    "tomato_bacterial_spot"                             : "tomato_bacterial_spot",
    # ── Apple diseases ────────────────────────────────────────────────────────
    "apple_apple_scab"                                  : "apple_scab",
    "apple_scab"                                        : "apple_scab",
    "apple_black_rot"                                   : "apple_black_rot",
    "apple_cedar_apple_rust"                            : "apple_cedar_rust",
    "apple_cedar_rust"                                  : "apple_cedar_rust",
    # ── Corn / Maize diseases ─────────────────────────────────────────────────
    "corn_maize_common_rust"                            : "corn_common_rust",
    "corn_common_rust"                                  : "corn_common_rust",
    "corn_maize_northern_leaf_blight"                   : "corn_northern_leaf_blight",
    "corn_northern_leaf_blight"                         : "corn_northern_leaf_blight",
    "corn_maize_cercospora_leaf_spot_gray_leaf_spot"    : "corn_gray_leaf_spot",
    "corn_gray_leaf_spot"                               : "corn_gray_leaf_spot",
    # ── Grape diseases ────────────────────────────────────────────────────────
    "grape_black_rot"                                   : "grape_black_rot",
    "grape_esca_black_measles"                          : "grape_esca",
    "grape_esca"                                        : "grape_esca",
    "grape_leaf_blight_isariopsis_leaf_spot"            : "grape_leaf_blight",
    "grape_leaf_blight"                                 : "grape_leaf_blight",
    # ── Potato diseases ───────────────────────────────────────────────────────
    "potato_early_blight"                               : "potato_early_blight",
    "potato_late_blight"                                : "potato_late_blight",
    # ── Other crops ───────────────────────────────────────────────────────────
    "pepper_bell_bacterial_spot"                        : "pepper_bell_bacterial_spot",
    "strawberry_leaf_scorch"                            : "strawberry_leaf_scorch",
    "cherry_powdery_mildew"                             : "cherry_powdery_mildew",
    "cherry_including_sour_powdery_mildew"              : "cherry_powdery_mildew",
    "peach_bacterial_spot"                              : "peach_bacterial_spot",
    "squash_powdery_mildew"                             : "squash_powdery_mildew",
    "orange_haunglongbing_citrus_greening"              : "orange_huanglongbing",
    "orange_huanglongbing"                              : "orange_huanglongbing",
}


def normalize_label(raw_name: str) -> str:
    """
    Converts any raw dataset folder name to a canonical snake_case class label.

    9-Step transformation pipeline:
      1. Strip leading/trailing whitespace.
      2. Lowercase everything.
      3. Collapse sequences of underscores (e.g. ___) into a single underscore.
      4. Replace all whitespace runs and hyphens with a single underscore.
      5. Remove any character that is not alphanumeric or underscore.
      6. Strip leading/trailing underscores.
      7. Collapse any remaining consecutive underscores.
      8. Exact lookup in LABEL_ALIASES → return canonical name if found.
      9. Fuzzy de-duplication: strip repeated plant-name prefix, then re-check
         aliases (e.g. "tomato_tomato_mosaic_virus" → "tomato_mosaic_virus").

    Examples
    --------
    >>> normalize_label("Tomato___Early_blight")   → 'tomato_early_blight'
    >>> normalize_label("Tomato Early Blight")     → 'tomato_early_blight'
    >>> normalize_label("tomato-early-blight")     → 'tomato_early_blight'
    >>> normalize_label("Tomato_Tomato_mosaic_virus") → 'tomato_mosaic_virus'
    """
    if not isinstance(raw_name, str) or not raw_name.strip():
        return "unknown"

    s = raw_name.strip()
    s = s.lower()
    s = re.sub(r"_{2,}", "_", s)
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"[^a-z0-9_]", "", s)
    s = s.strip("_")
    s = re.sub(r"_{2,}", "_", s)

    if s in LABEL_ALIASES:
        return LABEL_ALIASES[s]

    parts = s.split("_")
    if len(parts) > 2 and parts[0] == parts[1]:
        deduplicated = "_".join([parts[0]] + parts[2:])
        if deduplicated in LABEL_ALIASES:
            return LABEL_ALIASES[deduplicated]

    return s


# ══════════════════════════════════════════════════════════════════════════════
# § 7 ── DATASET MERGING & TRAIN / VAL SPLIT
# ══════════════════════════════════════════════════════════════════════════════

def _find_class_dirs(
    extraction_root : Path,
    search_roots    : list[str],
    ignore_dirs     : frozenset,
    valid_extensions: frozenset,
    logger          : logging.Logger,
) -> dict[str, list[Path]]:
    """
    Discovers class folders inside a dataset extraction root.
    Tries explicit search_roots first; falls back to deep rglob walk if empty.
    """
    raw_class_map: dict[str, list[Path]] = defaultdict(list)

    def _scan_dir(candidate: Path) -> int:
        found = 0
        if not candidate.is_dir():
            return 0
        for entry in sorted(candidate.iterdir()):
            if not entry.is_dir() or entry.name.lower() in ignore_dirs:
                continue
            imgs = [
                f for f in entry.iterdir()
                if f.is_file() and f.suffix.lower() in valid_extensions
            ]
            if imgs:
                raw_class_map[entry.name].extend(imgs)
                found += len(imgs)
        return found

    collected = 0
    for sub in search_roots:
        candidate  = extraction_root / sub if sub else extraction_root
        collected += _scan_dir(candidate)

    if collected == 0:
        logger.warning(
            f"  Explicit search_roots yielded no images for "
            f"{extraction_root.name}. Falling back to deep directory walk."
        )
        for dirpath in sorted(extraction_root.rglob("*")):
            if dirpath.is_dir() and dirpath.name.lower() not in ignore_dirs:
                imgs = [
                    f for f in dirpath.iterdir()
                    if f.is_file() and f.suffix.lower() in valid_extensions
                ]
                if imgs:
                    raw_class_map[dirpath.name].extend(imgs)

    return dict(raw_class_map)


def _safe_copy(src: Path, dst_dir: Path) -> Optional[str]:
    """Copies src to dst_dir with collision-safe filename handling."""
    dst = dst_dir / src.name
    if dst.exists():
        dst = dst_dir / f"{src.parent.name}_{src.name}"
    try:
        shutil.copy2(src, dst)
        return None
    except Exception as exc:
        return str(exc)


def merge_and_split(
    dataset_configs  : list[dict],
    extraction_roots : dict[str, Path],
    cfg              : Config,
    logger           : logging.Logger,
) -> dict:
    """
    Merges all valid datasets into canonical class folders, then produces
    an 85/15 train/val split inside cfg.PROCESSED_DIR.
    """
    random.seed(cfg.RANDOM_SEED)
    merged: dict[str, list[Path]] = defaultdict(list)

    logger.info(f"\n{'═'*60}")
    logger.info("  PHASE: Collecting & normalising labels across datasets")
    logger.info(f"{'═'*60}")

    for ds in dataset_configs:
        name = ds["name"]
        root = extraction_roots.get(name)

        if root is None or not root.exists():
            logger.warning(f"  Skipping {name} — extraction root not found.")
            continue

        logger.info(f"\n  📂 Processing: {name}")
        raw_map = _find_class_dirs(
            extraction_root  = root,
            search_roots     = ds.get("search_roots", [""]),
            ignore_dirs      = cfg.IGNORE_DIRS,
            valid_extensions = cfg.VALID_EXTENSIONS,
            logger           = logger,
        )

        if not raw_map:
            logger.warning(f"  No class folders found under {root}.")
            continue

        for raw_label, paths in raw_map.items():
            canonical = normalize_label(raw_label)
            merged[canonical].extend(paths)
            logger.debug(f"    {raw_label!r:50s} → {canonical!r} ({len(paths)} images)")

        logger.info(
            f"  {name}: {len(raw_map)} raw classes | "
            f"{sum(len(v) for v in raw_map.values()):,} images"
        )

    logger.info(f"\n{'═'*60}")
    logger.info("  PHASE: Train / Val split & file copy")
    logger.info(f"{'═'*60}")

    stats = {
        "classes_total"  : 0,
        "classes_skipped": 0,
        "images_train"   : 0,
        "images_val"     : 0,
        "copy_errors"    : 0,
    }

    for label, paths in sorted(merged.items()):
        if len(paths) < cfg.MIN_PER_CLASS:
            logger.info(f"  ⏭️  Skipping '{label}': {len(paths)} images < {cfg.MIN_PER_CLASS}.")
            stats["classes_skipped"] += 1
            continue

        random.shuffle(paths)
        split_idx   = max(1, int(len(paths) * (1.0 - cfg.VAL_SPLIT)))
        train_paths = paths[:split_idx]
        val_paths   = paths[split_idx:]

        train_dest = cfg.PROCESSED_DIR / "train" / label
        val_dest   = cfg.PROCESSED_DIR / "val"   / label
        train_dest.mkdir(parents=True, exist_ok=True)
        val_dest.mkdir(parents=True, exist_ok=True)

        for src in train_paths:
            err = _safe_copy(src, train_dest)
            if err:
                stats["copy_errors"] += 1

        for src in val_paths:
            err = _safe_copy(src, val_dest)
            if err:
                stats["copy_errors"] += 1

        stats["classes_total"]  += 1
        stats["images_train"]   += len(train_paths)
        stats["images_val"]     += len(val_paths)
        logger.info(
            f"  ✓ {label:<45s} | train={len(train_paths):>5,}  val={len(val_paths):>4,}"
        )

    return stats


# ══════════════════════════════════════════════════════════════════════════════
# § 8 ── CLASS MANIFEST GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_manifest(cfg: Config, logger: logging.Logger) -> dict:
    """
    Scans PROCESSED_DIR/train/ for class folders and writes class_manifest.json.

    Manifest fields:
        num_classes     : int
        class_names     : list[str]  (sorted, canonical snake_case)
        label_to_index  : dict[str → int]
        index_to_label  : dict[str → str]   (str keys for JSON compliance)
        generated_at    : ISO-8601 timestamp
        image_size      : [380, 380]  — EfficientNetB4 native resolution
        model_target    : "EfficientNetB4"
    """
    train_dir = cfg.PROCESSED_DIR / "train"
    if not train_dir.exists():
        raise FileNotFoundError(f"Processed train directory not found: {train_dir}")

    class_names = sorted(d.name for d in train_dir.iterdir() if d.is_dir())

    manifest = {
        "num_classes"   : len(class_names),
        "class_names"   : class_names,
        "label_to_index": {name: idx for idx, name in enumerate(class_names)},
        "index_to_label": {str(idx): name for idx, name in enumerate(class_names)},
        "generated_at"  : datetime.now().isoformat(),
        "image_size"    : [380, 380],
        "model_target"  : "EfficientNetB4",
    }

    with open(cfg.MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info(f"Manifest saved → {cfg.MANIFEST_PATH}")
    logger.info(f"  Classes : {manifest['num_classes']}")
    logger.info(f"  Preview : {class_names[:5]}{'...' if len(class_names) > 5 else ''}")
    return manifest


# ══════════════════════════════════════════════════════════════════════════════
# § 9 ★ NEW — SSD-READY ZIP ARCHIVAL
#
#  WHY THIS EXISTS:
#  Reading 80,000+ individual image files from Google Drive during tf.data
#  training causes severe I/O latency. Each file open() is a separate network
#  request over Drive's FUSE mount (~3–15ms per file × 80k images × epochs).
#
#  THE SOLUTION:
#  Pack everything into ONE zip on Drive. Cell 2 copies that single large file
#  to the Colab SSD (/content/) in one streaming copy (~1–3 min), then
#  extracts in place. Training then reads from local NVMe SSD at full speed.
#
#  ZIP STRUCTURE PRODUCED:
#  Nabatech_Clean_Data.zip
#  └── Nabatech_Clean_Data/
#      ├── train/
#      │   ├── tomato_early_blight/
#      │   │   ├── img001.jpg
#      │   │   └── ...
#      │   └── <other classes>/
#      └── val/
#          └── <same class structure>
# ══════════════════════════════════════════════════════════════════════════════

def archive_processed_to_zip(cfg: Config, logger: logging.Logger) -> dict:
    """
    Compresses cfg.PROCESSED_DIR into a single ZIP at cfg.ZIP_OUTPUT_PATH.

    Design decisions:
      - ZIP_STORED (no compression) is used intentionally. JPEG/PNG files are
        already compressed; re-compressing them wastes CPU time for near-zero
        space savings. The priority is copy speed, not archive size.
      - A running progress counter logs every 5% to confirm the operation is
        alive (large datasets take 10–20 minutes writing to Drive).
      - If a partial/corrupt zip exists from a previous failed run, it is
        deleted before starting to avoid an unreadable archive.
      - arcname strips cfg.DATA_DIR from every path so the zip is portable:
        extracted on any machine, paths start with ZIP_INNER_ROOT/train/...

    Returns
    -------
    dict with keys: zip_path, total_files, zip_size_gb
    """
    zip_path  = cfg.ZIP_OUTPUT_PATH
    inner_root = cfg.ZIP_INNER_ROOT

    # ── Guard: processed dir must exist and be non-empty ─────────────────────
    if not cfg.PROCESSED_DIR.exists():
        raise FileNotFoundError(
            f"Processed directory not found: {cfg.PROCESSED_DIR}\n"
            "Run Stages 1–7 before Stage 8."
        )

    # ── Collect all files to archive ─────────────────────────────────────────
    logger.info(f"\n{'═'*60}")
    logger.info("  STAGE 8: Collecting files for ZIP archival...")
    logger.info(f"{'═'*60}")

    all_files: list[Path] = [
        p for p in cfg.PROCESSED_DIR.rglob("*")
        if p.is_file()
    ]
    total = len(all_files)

    if total == 0:
        raise ValueError(
            "PROCESSED_DIR contains no files. "
            "Ensure Stages 1–7 completed successfully."
        )

    logger.info(f"  Files to archive : {total:,}")
    logger.info(f"  ZIP destination  : {zip_path}")
    logger.info(
        "  Compression      : ZIP_STORED (no compression — JPEGs are already "
        "compressed; priority is copy speed over disk saving)"
    )

    # ── Remove any stale partial zip from a previous failed run ──────────────
    if zip_path.exists():
        logger.warning(f"  Existing ZIP found at {zip_path} — removing before re-archive.")
        zip_path.unlink()

    # ── Stream files into zip with progress reporting ─────────────────────────
    report_every = max(1, total // 20)   # log every ~5 %
    logger.info(f"\n  Archiving {total:,} files (logging every 5%)...")

    start_time = datetime.now()

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_STORED,
                         allowZip64=True) as zf:
        for i, file_path in enumerate(all_files, 1):
            # Build the arcname:
            # file_path = .../data/processed/train/tomato_early_blight/img.jpg
            # relative  = train/tomato_early_blight/img.jpg
            # arcname   = Nabatech_Clean_Data/train/tomato_early_blight/img.jpg
            try:
                relative = file_path.relative_to(cfg.PROCESSED_DIR)
                arcname  = f"{inner_root}/{relative}"
                zf.write(file_path, arcname=arcname)
            except Exception as exc:
                # Log the error but do NOT abort — one bad file shouldn't kill
                # an hour-long archive operation
                logger.warning(f"  Skipping {file_path.name}: {exc}")
                continue

            # Progress logging
            if i % report_every == 0 or i == total:
                elapsed  = (datetime.now() - start_time).total_seconds()
                pct      = int(i / total * 100)
                rate     = i / elapsed if elapsed > 0 else 0
                eta_secs = int((total - i) / rate) if rate > 0 else 0
                logger.info(
                    f"  [{pct:>3}%] {i:>7,}/{total:,} files | "
                    f"{elapsed:.0f}s elapsed | ETA ~{eta_secs}s"
                )

    # ── Report final zip metadata ─────────────────────────────────────────────
    zip_size_bytes = zip_path.stat().st_size
    zip_size_gb    = zip_size_bytes / (1024 ** 3)
    total_secs     = (datetime.now() - start_time).total_seconds()

    result = {
        "zip_path"    : str(zip_path),
        "total_files" : total,
        "zip_size_gb" : round(zip_size_gb, 3),
        "duration_min": round(total_secs / 60, 1),
    }

    logger.info(f"\n  ✅ ZIP archive complete!")
    logger.info(f"  📦 Path     : {zip_path}")
    logger.info(f"  📊 Size     : {zip_size_gb:.2f} GB")
    logger.info(f"  🗂️  Files    : {total:,}")
    logger.info(f"  ⏱️  Duration : {total_secs/60:.1f} minutes")
    logger.info(
        f"\n  ▶  Next: Copy this ZIP path for Cell 2 (Training Kickoff):\n"
        f"     '{zip_path}'"
    )

    return result


# ══════════════════════════════════════════════════════════════════════════════
# § 10 ── PIPELINE ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline() -> None:
    """
    Entry point. Executes all 8 pipeline stages in order.
    Any unhandled exception is logged with a full traceback before re-raising.
    """
    cfg    = Config()
    logger = setup_logger(cfg.LOG_FILE)

    banner = [
        "╔══════════════════════════════════════════════════════╗",
        "║      NABATECH DATA PIPELINE v2.0 — STARTING         ║",
        f"║      {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}                             ║",
        "╚══════════════════════════════════════════════════════╝",
    ]
    for line in banner:
        logger.info(line)

    try:
        logger.info("\n[Stage 1/8] Mounting Google Drive...")
        mount_drive(logger)

        logger.info("\n[Stage 2/8] Creating folder structure...")
        create_folder_structure(cfg, logger)

        logger.info("\n[Stage 3/8] Authenticating with Kaggle...")
        setup_kaggle(cfg, logger)

        logger.info("\n[Stage 4/8] Downloading datasets...")
        extraction_roots = download_datasets(cfg, logger)

        logger.info("\n[Stage 5/8] Validating & purging corrupted images...")
        all_raw_roots = [r for r in extraction_roots.values() if r.exists()]
        val_stats     = validate_and_purge(all_raw_roots, cfg, logger)

        logger.info("\n[Stage 6/8] Merging datasets & splitting train/val...")
        merge_stats = merge_and_split(cfg.DATASETS, extraction_roots, cfg, logger)

        logger.info("\n[Stage 7/8] Generating class manifest...")
        manifest = generate_manifest(cfg, logger)

        logger.info("\n[Stage 8/8] Archiving processed dataset to SSD-ready ZIP...")
        zip_stats = archive_processed_to_zip(cfg, logger)

    except Exception:
        logger.critical("Pipeline aborted. Full traceback:\n" + traceback.format_exc())
        raise

    # ── Final summary ─────────────────────────────────────────────────────────
    summary = [
        "",
        "╔══════════════════════════════════════════════════════════════╗",
        "║           NABATECH PIPELINE v2.0 — COMPLETE                 ║",
        "╠══════════════════════════════════════════════════════════════╣",
        f"║  Images scanned    : {val_stats['scanned']:>8,}                         ║",
        f"║  Corrupted purged  : {val_stats['deleted']:>8,}                         ║",
        f"║  Classes retained  : {merge_stats['classes_total']:>8,}                         ║",
        f"║  Classes skipped   : {merge_stats['classes_skipped']:>8,}                         ║",
        f"║  Train images      : {merge_stats['images_train']:>8,}                         ║",
        f"║  Val images        : {merge_stats['images_val']:>8,}                         ║",
        f"║  ZIP size          : {zip_stats['zip_size_gb']:>7.2f} GB                        ║",
        f"║  ZIP duration      : {zip_stats['duration_min']:>6.1f} min                        ║",
        "╠══════════════════════════════════════════════════════════════╣",
        "║  Outputs:                                                    ║",
        "║  📦 Nabatech/Nabatech_Clean_Data.zip  ← use in Cell 2      ║",
        "║  📋 Nabatech/class_manifest.json                            ║",
        "║  📝 Nabatech/pipeline.log                                   ║",
        "╠══════════════════════════════════════════════════════════════╣",
        "║  ▶  Next step: Open Cell 2 — Training Kickoff Script        ║",
        "╚══════════════════════════════════════════════════════════════╝",
    ]
    for line in summary:
        logger.info(line)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_pipeline()
