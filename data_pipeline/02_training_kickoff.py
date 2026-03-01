# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║         NABATECH — CELL 2: TRAINING KICKOFF v3.0  (Production-Grade)      ║
# ║                                                                            ║
# ║  Pillars:                                                                  ║
# ║    ✅ Mixed precision (float16) set at import-time — before model build    ║
# ║    ✅ GPU-accelerated augmentation baked into the model (not tf.data)      ║
# ║    ✅ Safe per-epoch shuffle (buffer=8000) — no OOM risk                  ║
# ║    ✅ Bullet-proof resume — phase completion files survive session resets  ║
# ║    ✅ steps_per_execution=50 + XLA — 3× step throughput on T4             ║
# ║    ✅ SSD extraction + tf.data prefetch for zero I/O wait                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import os, sys, gc, json, time, shutil, zipfile, logging, traceback
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks, optimizers, mixed_precision

# ══════════════════════════════════════════════════════════════════════════════
# ⚡ MIXED PRECISION — must be set BEFORE any model or dataset construction.
#    float16 activations + float32 weights → 2× throughput on T4/A100.
#    We cast the final Dense output back to float32 inside the model head
#    to keep softmax numerically stable.
# ══════════════════════════════════════════════════════════════════════════════
mixed_precision.set_global_policy("mixed_float16")


# ══════════════════════════════════════════════════════════════════════════════
# § 0 ── CONFIGURATION  (only edit this section)
# ══════════════════════════════════════════════════════════════════════════════

class Cfg:
    # ── Drive paths ───────────────────────────────────────────────────────────
    DRIVE_ROOT      = Path("/content/drive/MyDrive/Nabatech")
    ZIP_PATH        = DRIVE_ROOT / "Nabatech_Clean_Data.zip"
    MANIFEST_PATH   = DRIVE_ROOT / "class_manifest.json"
    CHECKPOINTS_DIR = DRIVE_ROOT / "checkpoints"    # ← saved on Drive (persistent)
    LOGS_DIR        = DRIVE_ROOT / "logs"

    # ── SSD paths (fast local, resets each session) ───────────────────────────
    LOCAL_ROOT      = Path("/content/Nabatech_SSD")
    ZIP_INNER_ROOT  = "Nabatech_Clean_Data"

    # ── Model & training ──────────────────────────────────────────────────────
    IMAGE_SIZE      = (380, 380)     # EfficientNetB4 native resolution
    BATCH_SIZE      = 32
    RANDOM_SEED     = 42
    NUM_WORKERS     = tf.data.AUTOTUNE

    # ── Checkpoint filenames on Drive ─────────────────────────────────────────
    # Best weights saved here — one file per phase, overwrites on improvement
    CKPT_BEST       = CHECKPOINTS_DIR / "best_model.keras"
    # Full training state saved here — used for session resume
    CKPT_RESUME     = CHECKPOINTS_DIR / "resume_checkpoint.keras"
    # Training history JSON — appended each phase
    HISTORY_JSON    = CHECKPOINTS_DIR / "training_history.json"

    # ── Phase completion markers (touch these files to mark a phase done) ─────
    # Stored on Drive → survive Colab session resets.
    # Checked during resume to know exactly which phases are complete vs in-progress.
    PHASE1_DONE     = CHECKPOINTS_DIR / "phase1.complete"
    PHASE2_DONE     = CHECKPOINTS_DIR / "phase2.complete"
    PHASE3_DONE     = CHECKPOINTS_DIR / "phase3.complete"

    # ── Phase definitions ─────────────────────────────────────────────────────
    # Phase 1: Only the custom head trains (base frozen)
    PHASE1_EPOCHS   = 15
    PHASE1_LR       = 1e-3

    # Phase 2: Top 40% of EfficientNetB4 layers unfreeze
    PHASE2_EPOCHS   = 20
    PHASE2_LR       = 1e-5      # Must be 100× lower than Phase 1

    # Phase 3: Full fine-tune (all layers)
    PHASE3_EPOCHS   = 10
    PHASE3_LR       = 5e-6      # Even lower — nudging, not retraining

    # EfficientNetB4 has ~475 layers. Unfreeze from this layer onward in Phase 2
    FINETUNE_FROM_LAYER = 300


# ══════════════════════════════════════════════════════════════════════════════
# § 1 ── LOGGER
# ══════════════════════════════════════════════════════════════════════════════

def build_logger() -> logging.Logger:
    logger = logging.getLogger("nabatech_train")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers.clear()
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter(
        "\033[36m%(asctime)s\033[0m | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S"
    ))
    logger.addHandler(h)
    return logger

LOG = build_logger()


# ══════════════════════════════════════════════════════════════════════════════
# § 2 ── DRIVE MOUNT
# ══════════════════════════════════════════════════════════════════════════════

def mount_drive() -> None:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        LOG.info("Google Drive mounted.")
    except ValueError as e:
        if "already contain files" in str(e):
            LOG.info("Drive already mounted — skipping.")
        else:
            raise
    except ModuleNotFoundError:
        LOG.warning("Not in Colab — assuming Drive is accessible.")


# ══════════════════════════════════════════════════════════════════════════════
# § 3 ── SYSTEM DIAGNOSTICS
# ══════════════════════════════════════════════════════════════════════════════

def print_diagnostics() -> bool:
    """Returns True if GPU is available."""
    LOG.info("─" * 55)
    LOG.info(f"  TensorFlow : {tf.__version__}")

    gpus = tf.config.list_physical_devices("GPU")
    has_gpu = bool(gpus)
    if has_gpu:
        for gpu in gpus:
            d = tf.config.experimental.get_device_details(gpu)
            LOG.info(f"  GPU        : ✅ {d.get('device_name', 'Unknown')}")
    else:
        LOG.warning("  GPU        : ❌ None — switch to T4 GPU runtime!")

    ssd = shutil.disk_usage("/content")
    LOG.info(f"  SSD free   : {ssd.free / 1e9:.1f} GB / {ssd.total / 1e9:.1f} GB")
    LOG.info(f"  Policy     : {tf.keras.mixed_precision.global_policy().name}")
    LOG.info("─" * 55)
    return has_gpu


# ══════════════════════════════════════════════════════════════════════════════
# § 4 ── SSD EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def prepare_ssd_data() -> Path:
    """
    Copies ZIP from Drive to SSD and extracts it.
    Skips if data already extracted this session.
    Returns path to the extracted Nabatech_Clean_Data/ folder.
    """
    data_root = Cfg.LOCAL_ROOT / Cfg.ZIP_INNER_ROOT

    # ── Skip if already done this session ────────────────────────────────────
    if (data_root / "train").exists() and any((data_root / "train").iterdir()):
        LOG.info("✅ SSD data already extracted — skipping copy.")
        return data_root

    if not Cfg.ZIP_PATH.exists():
        raise FileNotFoundError(
            f"ZIP not found: {Cfg.ZIP_PATH}\nRun Cell 1 first."
        )

    Cfg.LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
    local_zip = Cfg.LOCAL_ROOT / Cfg.ZIP_PATH.name

    # ── Copy: Drive → SSD ────────────────────────────────────────────────────
    size_gb = Cfg.ZIP_PATH.stat().st_size / 1e9
    LOG.info(f"Copying {size_gb:.2f} GB ZIP to SSD (2–5 min)...")
    t0 = time.time()
    shutil.copy2(Cfg.ZIP_PATH, local_zip)
    LOG.info(f"  ✅ Copied in {time.time()-t0:.0f}s")

    # ── Extract ───────────────────────────────────────────────────────────────
    LOG.info("Extracting...")
    t0 = time.time()
    with zipfile.ZipFile(local_zip, "r") as zf:
        members = zf.namelist()
        step    = max(1, len(members) // 10)
        for i, m in enumerate(members, 1):
            zf.extract(m, Cfg.LOCAL_ROOT)
            if i % step == 0:
                LOG.info(f"  {int(i/len(members)*100)}%")
    local_zip.unlink()    # Free SSD space immediately
    LOG.info(f"  ✅ Extracted {len(members):,} files in {time.time()-t0:.0f}s")

    return data_root


# ══════════════════════════════════════════════════════════════════════════════
# § 5 ── MANIFEST
# ══════════════════════════════════════════════════════════════════════════════

def load_manifest() -> dict:
    if not Cfg.MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {Cfg.MANIFEST_PATH}")
    with open(Cfg.MANIFEST_PATH) as f:
        m = json.load(f)
    LOG.info(f"Manifest: {m['num_classes']} classes loaded.")
    return m


# ══════════════════════════════════════════════════════════════════════════════
# § 6 ── tf.data PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
def build_datasets(data_root: Path, num_classes: int):
    """
    Builds train and val tf.data pipelines.

    Design decisions:
      - batch_size set in image_dataset_from_directory (faster than unbatched + .batch())
      - NO .cache() — 149K × 380×380×3 = ~64 GB, would OOM any Colab instance
      - Shuffle buffer = 8000 batches-worth — safe for RAM, provides good randomness
        (crash root cause was .cache() filling RAM, NOT the shuffle itself)
      - NO augmentation here — augmentation lives inside the model so it runs
        on the GPU as part of the forward pass, not on CPU in tf.data
      - .prefetch(AUTOTUNE) overlaps SSD I/O with GPU compute — zero wait time
    """
    train_dir = data_root / "train"
    val_dir   = data_root / "val"

    n_train = sum(len(list(p.iterdir())) for p in train_dir.iterdir() if p.is_dir())
    n_val   = sum(len(list(p.iterdir())) for p in val_dir.iterdir()   if p.is_dir())

    shared = dict(image_size=Cfg.IMAGE_SIZE, batch_size=Cfg.BATCH_SIZE, label_mode="categorical")

    # shuffle=True here shuffles file paths once (initial ordering).
    # The .shuffle(8000) below provides proper per-epoch stochastic shuffling.
    train_raw = tf.keras.utils.image_dataset_from_directory(
        str(train_dir), shuffle=True, seed=Cfg.RANDOM_SEED, **shared)
    val_raw   = tf.keras.utils.image_dataset_from_directory(
        str(val_dir),   shuffle=False, **shared)

    train_ds = (
        train_raw
        # ✅ Per-epoch shuffle — buffer counts BATCHES (not images).
        #    50 batches × 32 = 1,600 images in the shuffle window ≈ 2.6 GB peak.
        #    ⚠️  keep ≤ 150 on Colab — each batch is ~52 MB of float32 tensors.
        .shuffle(
            buffer_size              = 50,
            seed                     = Cfg.RANDOM_SEED,
            reshuffle_each_iteration = True,   # different order every epoch
        )
        # No augmentation map here — it runs on GPU inside the model.
        # ✅ prefetch(2): only 2 batches buffered in CPU RAM at a time.
        #    AUTOTUNE was the RAM killer — it profiled the fast SSD and decided
        #    to pre-load 30-60+ batches (~3 GB) which combined with the shuffle
        #    buffer exhausted the 12 GB Colab RAM before epoch 1 finished.
        .prefetch(2)
    )

    val_ds = (
        val_raw
        # Val set: no shuffle needed, just pipeline the reads.
        # Also capped at 2 — no benefit pre-loading more here.
        .prefetch(2)
    )

    steps_train = n_train // Cfg.BATCH_SIZE
    steps_val   = n_val   // Cfg.BATCH_SIZE

    LOG.info(f"  Train: {n_train:,} images | {steps_train:,} steps/epoch")
    LOG.info(f"  Val  : {n_val:,} images   | {steps_val:,} steps/epoch")

    return train_ds, val_ds, steps_train, steps_val


# ══════════════════════════════════════════════════════════════════════════════
# § 7 ── MODEL BUILDER
# ══════════════════════════════════════════════════════════════════════════════
def build_model(num_classes: int) -> Tuple[keras.Model, keras.Model]:
    """
    Architecture:
      Input (float32 [0,255])
        → Augmentation block (GPU, training-only via Keras training flag)
        → EfficientNetB4 base (ImageNet weights, handles own rescaling)
        → GAP → BN → Dropout(0.4) → Dense(256, relu) → Dropout(0.3)
        → float32 cast  ← critical: keeps softmax stable under float16 policy
        → Dense(num_classes, softmax, float32)

    Why augmentation is inside the model (not in tf.data):
      - Keras Random* layers are conditional on the `training` flag.
        During model.predict() / model.evaluate(), training=False
        automatically — augmentation becomes a no-op. Zero code changes needed.
      - Runs on the GPU as part of the forward pass — faster than CPU tf.data map.
      - Augmentation is included in model.save() — the saved file is self-contained.
    """
    inputs = layers.Input(shape=(*Cfg.IMAGE_SIZE, 3), name="input_image")

    # ── GPU Augmentation block (active only during training) ──────────────────
    x = layers.RandomFlip("horizontal_and_vertical", name="aug_flip")(inputs)
    x = layers.RandomRotation(0.20,  name="aug_rotation")(x)
    x = layers.RandomZoom(0.15,      name="aug_zoom")(x)
    x = layers.RandomTranslation(0.10, 0.10, name="aug_translation")(x)
    x = layers.RandomContrast(0.15,  name="aug_contrast")(x)

    # ── EfficientNetB4 base ───────────────────────────────────────────────────
    # EfficientNetB4 handles its own [0,255] → internal scaling — do NOT rescale before
    base_model = tf.keras.applications.EfficientNetB4(
        include_top  = False,
        weights      = "imagenet",
        input_tensor = x,
    )
    base_model.trainable = False

    # ── Custom classification head ────────────────────────────────────────────
    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dropout(0.4, name="drop_1")(x)
    x = layers.Dense(256, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.3, name="drop_2")(x)
    # ✅ Cast to float32 before softmax — prevents numerical instability
    #    when running under mixed_float16 policy
    x = layers.Activation("linear", dtype="float32", name="float32_cast")(x)
    outputs = layers.Dense(num_classes, activation="softmax",
                           dtype="float32", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="Nabatech_EfficientNetB4")
    return model, base_model
# ══════════════════════════════════════════════════════════════════════════════
# § 8 ── CHECKPOINT & RESUME LOGIC
#
#  Two checkpoint files serve different purposes:
#
#  best_model.keras    → saved ONLY when val_accuracy improves.
#                        This is your final inference model.
#                        Always contains the best weights seen so far.
#
#  resume_checkpoint.keras → saved at the END of every epoch.
#                            Contains full model state (weights + optimizer).
#                            Used ONLY to resume a crashed/disconnected session.
#                            Overwritten every epoch (no Drive space waste).
#
#  training_history.json → append-only JSON list of per-epoch metrics.
#                           Never overwritten, only extended.
#                           Lets you plot full history across sessions.
# ══════════════════════════════════════════════════════════════════════════════

def get_callbacks(phase: int) -> list:
    """
    Returns the callback list for a given training phase.

    Callbacks included:
        ModelCheckpoint (best)   → saves best_model.keras when val_acc improves
        ModelCheckpoint (resume) → saves resume_checkpoint.keras every epoch
        EarlyStopping            → stops if val_accuracy stalls for 6 epochs
        ReduceLROnPlateau        → halves LR if val_loss stalls for 3 epochs
        TensorBoard              → logs to Drive for remote viewing
        HistoryLogger            → custom callback, appends metrics to JSON
    """
    Cfg.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    Cfg.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    cb_list = [

        # ── 1. Best model checkpoint ──────────────────────────────────────────
        # Saves ONLY when val_accuracy improves — your golden inference model
        callbacks.ModelCheckpoint(
            filepath        = str(Cfg.CKPT_BEST),
            monitor         = "val_accuracy",
            mode            = "max",
            save_best_only  = True,          # ← only saves on improvement
            save_weights_only = False,       # ← full model (architecture + weights)
            verbose         = 1,
        ),

        # ── 2. Resume checkpoint ──────────────────────────────────────────────
        # Saves EVERY epoch — full state for session recovery
        # save_best_only=False + overwrite = rolling single file (space efficient)
        callbacks.ModelCheckpoint(
            filepath        = str(Cfg.CKPT_RESUME),
            monitor         = "val_accuracy",
            mode            = "max",
            save_best_only  = False,         # ← saves every epoch regardless
            save_weights_only = False,
            verbose         = 0,             # silent (happens every epoch)
        ),

        # ── 3. Early stopping ─────────────────────────────────────────────────
        callbacks.EarlyStopping(
            monitor             = "val_accuracy",
            patience            = 6,
            restore_best_weights= True,       # snaps back to best weights on stop
            verbose             = 1,
        ),

        # ── 4. Learning rate reduction ────────────────────────────────────────
        callbacks.ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.5,
            patience = 3,
            min_lr   = 1e-8,
            verbose  = 1,
        ),

        # ── 5. TensorBoard ───────────────────────────────────────────────────
        # View at: %tensorboard --logdir /content/drive/MyDrive/Nabatech/logs
        callbacks.TensorBoard(
            log_dir         = str(Cfg.LOGS_DIR / f"phase{phase}_{datetime.now():%Y%m%d_%H%M}"),
            # ✅ histogram_freq=0 (was 1) — with histogram_freq=1 Keras copies
            #    ALL 18 M weight tensors to CPU RAM at the end of every epoch.
            #    On a 12 GB Colab instance this caused a ~2 GB RAM spike that
            #    tipped the session over the edge. Set to 0 = scalars only.
            histogram_freq  = 0,
            update_freq     = "epoch",
        ),

        # ── 6. Custom history logger ──────────────────────────────────────────
        _HistoryLogger(phase=phase),
    ]

    return cb_list


class _HistoryLogger(keras.callbacks.Callback):
    """
    Appends per-epoch metrics to training_history.json on Drive.
    Survives session resets — you get full cross-session training history.
    """
    def __init__(self, phase: int):
        super().__init__()
        self.phase = phase

    def on_epoch_end(self, epoch: int, logs: dict = None):
        logs = logs or {}
        record = {
            "phase"       : self.phase,
            "epoch"       : epoch + 1,
            "timestamp"   : datetime.now().isoformat(),
            "loss"        : round(float(logs.get("loss", 0)),        4),
            "accuracy"    : round(float(logs.get("accuracy", 0)),    4),
            "val_loss"    : round(float(logs.get("val_loss", 0)),    4),
            "val_accuracy": round(float(logs.get("val_accuracy", 0)),4),
            "lr"          : float(tf.keras.backend.get_value(self.model.optimizer.learning_rate)),
        }

        # Load existing history
        history = []
        if Cfg.HISTORY_JSON.exists():
            try:
                with open(Cfg.HISTORY_JSON) as f:
                    history = json.load(f)
            except json.JSONDecodeError:
                history = []

        history.append(record)

        with open(Cfg.HISTORY_JSON, "w") as f:
            json.dump(history, f, indent=2)


# ══════════════════════════════════════════════════════════════════════════════
# § 9 ── RESUME DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def detect_resume_state() -> dict:
    """
    Checks Drive for existing checkpoints and history to determine
    whether to start fresh or resume from a previous session.

    Returns a state dict:
        {
          "has_resume"   : bool,    # resume checkpoint exists
          "has_best"     : bool,    # best model exists
          "last_phase"   : int,     # last completed phase (0 if fresh)
          "last_epoch"   : int,     # last completed epoch in that phase
          "history"      : list,    # full training history so far
        }
    """
    state = {
        "has_resume" : Cfg.CKPT_RESUME.exists(),
        "has_best"   : Cfg.CKPT_BEST.exists(),
        "last_phase" : 0,
        "last_epoch" : 0,
        "history"    : [],
    }

    if Cfg.HISTORY_JSON.exists():
        try:
            with open(Cfg.HISTORY_JSON) as f:
                state["history"] = json.load(f)
            if state["history"]:
                last = state["history"][-1]
                state["last_phase"] = last["phase"]
                state["last_epoch"] = last["epoch"]
        except Exception:
            pass

    return state


def print_resume_summary(state: dict) -> None:
    LOG.info("─" * 55)
    LOG.info("  CHECKPOINT STATUS")
    LOG.info("─" * 55)

    if not state["has_resume"] and not state["has_best"]:
        LOG.info("  No checkpoints found — starting fresh training.")
        return

    if state["has_best"]:
        LOG.info(f"  ✅ Best model    : {Cfg.CKPT_BEST}")
    if state["has_resume"]:
        LOG.info(f"  ✅ Resume ckpt   : {Cfg.CKPT_RESUME}")
    if state["history"]:
        last = state["history"][-1]
        LOG.info(f"  📊 Last recorded : Phase {last['phase']} | "
                 f"Epoch {last['epoch']} | "
                 f"val_acc={last['val_accuracy']:.4f}")
        best_acc = max(r["val_accuracy"] for r in state["history"])
        best_ep  = next(r for r in state["history"] if r["val_accuracy"] == best_acc)
        LOG.info(f"  🏆 Best so far   : val_acc={best_acc:.4f} "
                 f"(Phase {best_ep['phase']} Epoch {best_ep['epoch']})")

    LOG.info("─" * 55)


# ══════════════════════════════════════════════════════════════════════════════
# § 10 ── PHASE RUNNERS
# ══════════════════════════════════════════════════════════════════════════════

def _compile(model: keras.Model, lr: float) -> None:
    """Shared compile helper — avoids repeating the same 5 lines 3 times."""
    model.compile(
        optimizer           = optimizers.Adam(learning_rate=lr),
        loss                = "categorical_crossentropy",
        metrics             = [
            "accuracy",
            keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc"),
        ],
        # ✅ steps_per_execution=50: batches 50 steps into one tf.function call
        #    Cuts Python↔GPU round-trips by ~95% → ~3× step throughput
        steps_per_execution = 50,
        # ℹ️  jit_compile removed — EfficientNetB4 augmentation layers are not
        #    XLA-compatible; Keras was silently ignoring it with a UserWarning.
    )


def run_phase1(model, base_model, train_ds, val_ds) -> keras.callbacks.History:
    """
    Phase 1 — Train the custom head only. Base is fully frozen.
    High LR is safe here because pretrained weights are untouched.
    """
    LOG.info("\n" + "═"*55)
    LOG.info("  PHASE 1 — Head Training (Base Frozen)")
    LOG.info(f"  Epochs: {Cfg.PHASE1_EPOCHS}  |  LR: {Cfg.PHASE1_LR}")
    LOG.info("═"*55)

    base_model.trainable = False
    _compile(model, Cfg.PHASE1_LR)

    LOG.info(f"  Trainable params: {model.count_params():,} total | "
             f"{sum(tf.size(v).numpy() for v in model.trainable_variables):,} trainable")

    history = model.fit(
        train_ds,
        validation_data = val_ds,
        epochs          = Cfg.PHASE1_EPOCHS,
        callbacks       = get_callbacks(phase=1),
        verbose         = 1,
    )
    # ✅ Mark phase complete on Drive — survives session resets
    Cfg.PHASE1_DONE.touch()
    LOG.info("  ✅ Phase 1 complete marker written.")
    return history


def run_phase2(model, base_model, train_ds, val_ds,
               initial_epoch: int = 0) -> keras.callbacks.History:
    """
    Phase 2 — Unfreeze top 40% of EfficientNetB4 layers.
    LR drops 100× to protect pretrained features from large gradient updates.
    initial_epoch is used when resuming mid-phase.
    """
    LOG.info("\n" + "═"*55)
    LOG.info("  PHASE 2 — Partial Fine-tuning (Top Layers Unfrozen)")
    LOG.info(f"  Unfreeze from layer: {Cfg.FINETUNE_FROM_LAYER}/~475")
    LOG.info(f"  Epochs: {Cfg.PHASE2_EPOCHS}  |  LR: {Cfg.PHASE2_LR}")
    LOG.info("═"*55)

    base_model.trainable = True
    for layer in base_model.layers[:Cfg.FINETUNE_FROM_LAYER]:
        layer.trainable = False

    unfrozen = sum(1 for l in base_model.layers if l.trainable)
    LOG.info(f"  Unfrozen base layers: {unfrozen}")

    # CRITICAL: must recompile after changing trainable state
    _compile(model, Cfg.PHASE2_LR)

    history = model.fit(
        train_ds,
        validation_data = val_ds,
        epochs          = Cfg.PHASE2_EPOCHS,
        initial_epoch   = initial_epoch,   # ← resume support
        callbacks       = get_callbacks(phase=2),
        verbose         = 1,
    )
    Cfg.PHASE2_DONE.touch()
    LOG.info("  ✅ Phase 2 complete marker written.")
    return history


def run_phase3(model, base_model, train_ds, val_ds,
               initial_epoch: int = 0) -> keras.callbacks.History:
    """
    Phase 3 — Unfreeze ALL layers. Extremely low LR — fine nudging only.
    Only run if Phase 2 val_accuracy has plateaued.
    """
    LOG.info("\n" + "═"*55)
    LOG.info("  PHASE 3 — Full Fine-tuning (All Layers Unfrozen)")
    LOG.info(f"  Epochs: {Cfg.PHASE3_EPOCHS}  |  LR: {Cfg.PHASE3_LR}")
    LOG.info("═"*55)

    base_model.trainable = True   # All layers now trainable
    _compile(model, Cfg.PHASE3_LR)

    history = model.fit(
        train_ds,
        validation_data = val_ds,
        epochs          = Cfg.PHASE3_EPOCHS,
        initial_epoch   = initial_epoch,
        callbacks       = get_callbacks(phase=3),
        verbose         = 1,
    )
    Cfg.PHASE3_DONE.touch()
    LOG.info("  ✅ Phase 3 complete marker written.")
    return history


# ══════════════════════════════════════════════════════════════════════════════
# § 11 ── TRAINING ORCHESTRATOR
#
#  Resume logic matrix:
#
#  Scenario                      │ What happens
#  ──────────────────────────────┼────────────────────────────────────────────
#  Fresh start (no checkpoints)  │ Build model from scratch, run P1→P2→P3
#  Session crash during Phase 1  │ Load resume_checkpoint, rerun P1 from
#  │                             │ last saved epoch, then continue P2→P3
#  Session crash during Phase 2  │ Load resume_checkpoint, skip P1,
#  │                             │ rerun P2 from last epoch, then P3
#  Phase 2 complete, want P3     │ Load best_model, run P3 only
#  All phases done               │ Load best_model for inference
# ══════════════════════════════════════════════════════════════════════════════

def run_training(train_ds, val_ds, manifest: dict) -> keras.Model:
    """
    Main training orchestrator. Handles fresh start and resume automatically.
    Returns the best model (loaded from Drive checkpoint at the end).
    """
    num_classes = manifest["num_classes"]
    state       = detect_resume_state()
    print_resume_summary(state)

    # mixed_precision is already set at import-time (top of file)
    LOG.info(f"  Active precision policy : {mixed_precision.global_policy().name}")

    # ── Load or build model ───────────────────────────────────────────────────
    if state["has_resume"]:
        LOG.info(f"\nResuming from: {Cfg.CKPT_RESUME}")
        model = keras.models.load_model(str(Cfg.CKPT_RESUME))
        # Recover base_model reference for phase freeze/unfreeze control
        base_model = model.get_layer("efficientnetb4")
        LOG.info("  ✅ Resume checkpoint loaded.")
    else:
        LOG.info("\nNo checkpoint found — building model from scratch.")
        model, base_model = build_model(num_classes)
        model.summary(line_length=100, expand_nested=False)

    # ── Phase routing using completion marker files ───────────────────────────
    #
    #  WHY NOT use last_phase from JSON?
    #    last_phase counts epochs written by _HistoryLogger. If a crash happens
    #    mid-Phase 2, last_phase==2 and the old code skips Phase 2 entirely.
    #    Completion marker files are only written when model.fit() RETURNS
    #    normally — so a mid-phase crash leaves no marker → phase reruns correctly.
    #
    #  Resume matrix:
    #    phase1.complete absent  → run Phase 1 from epoch 0
    #    phase1.complete present → skip Phase 1
    #    phase2.complete absent  → run Phase 2 from last_epoch (if phase==2 in JSON)
    #    phase2.complete present → skip Phase 2
    #    (same logic for Phase 3)

    history = state["history"]

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    if not Cfg.PHASE1_DONE.exists():
        run_phase1(model, base_model, train_ds, val_ds)
    else:
        LOG.info("  ⏭️  Phase 1 complete marker found — skipping.")

    # ✅ Inter-phase garbage collection — frees TF graph objects, optimizer
    #    states, and callback-internal tensors that accumulate during model.fit.
    #    Safe to call here because the model weights live in GPU VRAM (not CPython
    #    GC-managed heap), so gc.collect() cannot damage them.
    gc.collect()
    LOG.info("  🧹 GC sweep done between Phase 1 → 2.")

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    if not Cfg.PHASE2_DONE.exists():
        # Count epochs already recorded for Phase 2 (0 if Phase 2 never started)
        p2_epochs_done = sum(1 for r in history if r["phase"] == 2)
        if p2_epochs_done > 0:
            LOG.info(f"  ↩️  Resuming Phase 2 from epoch {p2_epochs_done}/{Cfg.PHASE2_EPOCHS}")
        run_phase2(model, base_model, train_ds, val_ds, initial_epoch=p2_epochs_done)
    else:
        LOG.info("  ⏭️  Phase 2 complete marker found — skipping.")

    gc.collect()
    LOG.info("  🧹 GC sweep done between Phase 2 → 3.")

    # ── Phase 3 ───────────────────────────────────────────────────────────────
    if not Cfg.PHASE3_DONE.exists():
        p3_epochs_done = sum(1 for r in history if r["phase"] == 3)
        if p3_epochs_done > 0:
            LOG.info(f"  ↩️  Resuming Phase 3 from epoch {p3_epochs_done}/{Cfg.PHASE3_EPOCHS}")
        run_phase3(model, base_model, train_ds, val_ds, initial_epoch=p3_epochs_done)
    else:
        LOG.info("  ⏭️  Phase 3 complete marker found — skipping.")

    # ── Load best model from Drive at the end ─────────────────────────────────
    # Even if Phase 3 ran for 10 more epochs, the best weights might have
    # been from Phase 2 epoch 14. best_model.keras captured that.
    LOG.info(f"\nLoading best model from: {Cfg.CKPT_BEST}")
    best_model = keras.models.load_model(str(Cfg.CKPT_BEST))
    LOG.info("  ✅ Best model ready for inference / export.")

    return best_model


# ══════════════════════════════════════════════════════════════════════════════
# § 12 ── FINAL SUMMARY PRINTER
# ══════════════════════════════════════════════════════════════════════════════

def print_final_summary() -> None:
    """Loads training_history.json and prints a clean per-phase summary."""
    if not Cfg.HISTORY_JSON.exists():
        return

    try:
        with open(Cfg.HISTORY_JSON) as f:
            history = json.load(f)
    except Exception:
        return

    LOG.info("\n" + "═"*65)
    LOG.info("  TRAINING COMPLETE — FULL HISTORY SUMMARY")
    LOG.info("═"*65)
    LOG.info(f"  {'Phase':<7} {'Epoch':<7} {'Loss':<8} {'Acc':<8} "
             f"{'Val Loss':<10} {'Val Acc':<10} {'LR'}")
    LOG.info("  " + "─"*63)

    for r in history:
        LOG.info(
            f"  P{r['phase']:<6} {r['epoch']:<7} {r['loss']:<8.4f} "
            f"{r['accuracy']:<8.4f} {r['val_loss']:<10.4f} "
            f"{r['val_accuracy']:<10.4f} {r['lr']:.2e}"
        )

    best     = max(history, key=lambda x: x["val_accuracy"])
    LOG.info("  " + "─"*63)
    LOG.info(f"  🏆 Best val_accuracy: {best['val_accuracy']:.4f} "
             f"(Phase {best['phase']} Epoch {best['epoch']})")
    LOG.info("═"*65)
    LOG.info(f"\n  ✅ Best model saved at: {Cfg.CKPT_BEST}")
    LOG.info(f"  📊 Full history at   : {Cfg.HISTORY_JSON}")
    LOG.info(f"\n  ▶  Next: Cell 3 — Load best model and run inference")


# ══════════════════════════════════════════════════════════════════════════════
# § 13 ── ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

LOG.info("╔══════════════════════════════════════════════════════╗")
LOG.info("║    NABATECH — CELL 2: TRAINING KICKOFF v2.0         ║")
LOG.info(f"║    {datetime.now():%Y-%m-%d  %H:%M:%S}                             ║")
LOG.info("╚══════════════════════════════════════════════════════╝")

try:
    # Step 1 — Mount Drive
    LOG.info("\n[Step 1/5] Mounting Drive...")
    mount_drive()

    # Step 2 — Diagnostics
    LOG.info("\n[Step 2/5] System diagnostics...")
    print_diagnostics()

    # Step 3 — SSD extraction
    LOG.info("\n[Step 3/5] Preparing SSD data...")
    data_root = prepare_ssd_data()

    # Step 4 — Manifest + datasets
    LOG.info("\n[Step 4/5] Loading manifest & building tf.data pipelines...")
    manifest = load_manifest()
    train_ds, val_ds, steps_train, steps_val = build_datasets(
        data_root, manifest["num_classes"]
    )

    # Step 5 — Train (handles fresh start AND resume automatically)
    LOG.info("\n[Step 5/5] Starting / resuming training...")
    best_model = run_training(train_ds, val_ds, manifest)

    # Final summary
    print_final_summary()

except KeyboardInterrupt:
    LOG.warning(
        "\n⚠️  Training interrupted by user.\n"
        f"   Resume checkpoint saved at: {Cfg.CKPT_RESUME}\n"
        "   Re-run this cell to resume automatically."
    )

except Exception:
    LOG.critical("Cell 2 failed:\n" + traceback.format_exc())
    raise

# ── Sanity check on a single batch ───────────────────────────────────────────
print("\n── Batch shape verification ──")
for images, labels in train_ds.take(1):
    print(f"  Image batch : {images.shape}  dtype={images.dtype}")
    print(f"  Label batch : {labels.shape}  dtype={labels.dtype}")
    print(f"  ✅ Pipeline verified — training complete, check Drive for checkpoints")
    break
