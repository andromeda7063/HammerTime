"""
Module M7: Training
Responsibility: Train HammerTime ST-GNN with Adam optimizer (weight decay 1e-4),
masked MAE or MSE over active nodes, MAE-based early stopping, and NaN guard.
Saves checkpoint to best.pt.
Standard: ASD-STE100 Plain English
"""

import csv
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import time
import uuid
import numpy as np
import torch
import torch.nn as nn
import yaml

from model import HammerTimeSTGNN, create_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("hammertime.train")


def _tensor_digest_update(digest, tensor) -> None:
    if tensor is None:
        digest.update(b"<none>")
        return
    value = tensor.detach().cpu().contiguous()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(json.dumps(list(value.shape)).encode("ascii"))
    digest.update(value.numpy().tobytes())


def _training_data_signature(train_loader, val_loader) -> str:
    """Fingerprint train/validation samples and unique graph inputs, never test data."""
    digest = hashlib.sha256()
    unique_snapshots = {}
    fingerprints = [getattr(getattr(loader, "dataset", None), "data_fingerprint", None)
                    for loader in (train_loader, val_loader)]
    if all(isinstance(item, str) and item for item in fingerprints):
        # Lazy (cohort_v4) datasets expose a content fingerprint of their
        # memory-mapped shards and window tables instead of materialized samples.
        digest.update(b"lazy-fingerprint-v1")
        for split_name, fingerprint in zip(("train", "validation"), fingerprints):
            digest.update(split_name.encode("ascii"))
            digest.update(fingerprint.encode("ascii"))
        return digest.hexdigest()
    for split_name, loader in (("train", train_loader), ("validation", val_loader)):
        dataset = getattr(loader, "dataset", None)
        samples = getattr(dataset, "samples", None)
        if samples is None:
            # Keep historical training usable with arbitrary iterable loaders.
            # Such a loader cannot provide the strong data-compatibility check
            # required to resume, so its last checkpoint is marked non-resumable.
            return None
        digest.update(split_name.encode("ascii"))
        digest.update(str(len(samples)).encode("ascii"))
        for index, sample in enumerate(samples):
            if not isinstance(sample, dict):
                raise ValueError("Resumable training dataset samples must be mappings.")
            identity = {
                "race_id": sample.get("race_id"),
                "input_start_time": sample.get("input_start_time"),
                "target_time": sample.get("target_time"),
                "time_sec": sample.get("time_sec"),
            }
            digest.update(json.dumps(identity, sort_keys=True, default=str,
                                     separators=(",", ":")).encode("utf-8"))
            digest.update(str(index).encode("ascii"))
            _tensor_digest_update(digest, sample.get("target"))
            _tensor_digest_update(digest, sample.get("mask"))
            _tensor_digest_update(digest, sample.get("aux_speed_target"))
            _tensor_digest_update(digest, sample.get("aux_speed_mask"))
            for snapshot in sample.get("snapshots", ()):
                race_id = str(getattr(snapshot, "race_id", ""))
                time_sec = float(getattr(snapshot, "time_sec", float("nan")))
                key = (race_id, time_sec)
                if key not in unique_snapshots:
                    unique_snapshots[key] = snapshot

    for key in sorted(unique_snapshots):
        snapshot = unique_snapshots[key]
        digest.update(json.dumps(key, separators=(",", ":")).encode("utf-8"))
        for field in ("x", "mask", "position_valid", "edge_index", "edge_attr",
                      "edge_index_race_progress", "edge_attr_race_progress",
                      "edge_index_physical_circuit", "edge_attr_physical_circuit",
                      "aligned_speed_kph", "aligned_speed_valid"):
            _tensor_digest_update(digest, getattr(snapshot, field, None))
        for field in ("driver_names", "position_coverage", "blocked_neighbor_count"):
            digest.update(repr(getattr(snapshot, field, None)).encode("utf-8"))
    return digest.hexdigest()


def _scaler_signature(train_loader) -> dict:
    dataset = getattr(train_loader, "dataset", None)
    feature_scaler = getattr(dataset, "feature_scaler", None)
    edge_scaler = getattr(dataset, "edge_feature_scaler", None)

    def standard_state(scaler):
        if scaler is None:
            return None
        fields = {}
        for name in ("mean_", "scale_", "var_"):
            value = getattr(scaler, name, None)
            if value is not None:
                fields[name] = np.asarray(value).tolist()
        if hasattr(scaler, "n_features_in_"):
            fields["n_features_in_"] = int(scaler.n_features_in_)
        return fields

    edge_state = edge_scaler.metadata() if edge_scaler is not None else None
    return {"feature": standard_state(feature_scaler), "edge": edge_state}


def _resume_signature(model, train_loader, val_loader, config: dict) -> dict:
    # Logging cadence is observational and must not make a resumable run appear
    # incompatible when the user changes how often progress is printed.
    signature_config = dict(config)
    if isinstance(signature_config.get("train"), dict):
        signature_config["train"] = dict(signature_config["train"])
        signature_config["train"].pop("log_every_batches", None)
    try:
        config_bytes = json.dumps(signature_config, sort_keys=True, separators=(",", ":"),
                                  allow_nan=False, default=str).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Training config cannot be fingerprinted for resume.") from exc
    model_shapes = {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                    for name, value in model.state_dict().items()}
    scaler = _scaler_signature(train_loader)
    scaler_bytes = json.dumps(scaler, sort_keys=True, separators=(",", ":"),
                              allow_nan=False, default=str).encode("utf-8")
    return {
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "data_sha256": _training_data_signature(train_loader, val_loader),
        "scaler_sha256": hashlib.sha256(scaler_bytes).hexdigest(),
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "model_state_shapes": model_shapes,
    }


def _loader_generator(loader):
    loader_generator = getattr(loader, "generator", None)
    if loader_generator is None:
        loader_generator = getattr(getattr(loader, "sampler", None), "generator", None)
    return loader_generator


def _capture_rng_state(train_loader, val_loader) -> dict:
    train_generator = _loader_generator(train_loader)
    val_generator = _loader_generator(val_loader)
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "train_loader_generator": train_generator.get_state() if train_generator is not None else None,
        "val_loader_generator": val_generator.get_state() if val_generator is not None else None,
    }


def _restore_rng_state(state: dict, train_loader, val_loader) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    train_generator = _loader_generator(train_loader)
    val_generator = _loader_generator(val_loader)
    if train_generator is not None and state.get("train_loader_generator") is not None:
        train_generator.set_state(state["train_loader_generator"].cpu())
    if val_generator is not None and state.get("val_loader_generator") is not None:
        val_generator.set_state(state["val_loader_generator"].cpu())


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        # Windows requires a writable descriptor for fsync/FlushFileBuffers.
        with temporary.open("rb+") as saved:
            os.fsync(saved.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_config(config_path: str = "configs/default.yaml") -> dict:
    """Load configuration dictionary."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def masked_l1_loss(preds: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """
    Compute mean absolute error strictly over active, unmasked nodes.
    """
    if preds.shape != targets.shape or masks.shape != targets.shape:
        raise ValueError("Predictions, targets, and masks must have the same shape.")
    valid = masks.bool()
    if not valid.any():
        raise ValueError("Cannot train a batch with no valid target nodes.")
    return torch.abs(preds[valid] - targets[valid]).mean()


def masked_mse_loss(preds: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Compute mean squared error over active target nodes only."""
    if preds.shape != targets.shape or masks.shape != targets.shape:
        raise ValueError("Predictions, targets, and masks must have the same shape.")
    valid = masks.bool()
    if not valid.any():
        raise ValueError("Cannot train a batch with no valid target nodes.")
    return torch.square(preds[valid] - targets[valid]).mean()


def masked_smooth_l1_loss(preds: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor, beta: float = 0.02) -> torch.Tensor:
    """Compute Smooth L1 (Huber) loss over active target nodes only."""
    if preds.shape != targets.shape or masks.shape != targets.shape:
        raise ValueError("Predictions, targets, and masks must have the same shape.")
    valid = masks.bool()
    if not valid.any():
        raise ValueError("Cannot train a batch with no valid target nodes.")
    return nn.functional.smooth_l1_loss(preds[valid], targets[valid], beta=beta, reduction="mean")


def masked_student_t_nll(preds: torch.Tensor, log_scale: torch.Tensor, targets: torch.Tensor,
                         masks: torch.Tensor, nu: float = 4.0) -> torch.Tensor:
    """Mean Student-t negative log-likelihood over active targets (location preds, scale exp(log_scale))."""
    valid = masks.bool() & torch.isfinite(targets)
    if not valid.any():
        return preds.sum() * 0.0
    z = (targets[valid] - preds[valid]) / torch.exp(log_scale[valid])
    nu_t = torch.as_tensor(nu, dtype=preds.dtype, device=preds.device)
    log_norm = (torch.lgamma((nu_t + 1) / 2) - torch.lgamma(nu_t / 2)
                - 0.5 * torch.log(nu_t * torch.pi))
    return (-(log_norm - log_scale[valid] - (nu_t + 1) / 2 * torch.log1p(z ** 2 / nu_t))).mean()


def masked_auxiliary_speed_loss(preds: torch.Tensor, targets_kph: torch.Tensor,
                                masks: torch.Tensor, scale_kph: float,
                                beta: float = 1.0) -> torch.Tensor:
    """Smooth L1 on normalized kph values, masking unavailable future observations."""
    if preds.shape != targets_kph.shape or masks.shape != targets_kph.shape:
        raise ValueError("Auxiliary speed predictions, targets, and masks must have the same shape.")
    if not np.isfinite(scale_kph) or scale_kph <= 0:
        raise ValueError("auxiliary.future_speed_scale_kph must be finite and positive.")
    valid = masks.bool() & torch.isfinite(targets_kph)
    if (valid & ~torch.isfinite(preds)).any():
        raise FloatingPointError("Non-finite future-speed prediction for a valid auxiliary target.")
    if not valid.any():
        return torch.nan_to_num(preds).sum() * 0.0
    normalized = targets_kph / float(scale_kph)
    return nn.functional.smooth_l1_loss(preds[valid], normalized[valid], beta=beta, reduction="mean")


@torch.no_grad()
def evaluate_val_metrics(model: nn.Module, val_loader, device: torch.device) -> dict:
    """Validation MAE (selection metric, unchanged) plus diagnostic R² over active targets."""
    model.eval()
    abs_sum = 0.0
    sq_sum = 0.0
    y_sum = 0.0
    y_sq_sum = 0.0
    count = 0
    for batch in val_loader:
        batch_snaps, targets, masks = batch[:3]
        targets = targets.to(device)
        masks = masks.to(device)
        preds = model(batch_snaps)
        valid = masks.bool()
        if valid.any():
            truth = targets[valid].double()
            residual = preds[valid].double() - truth
            abs_sum += float(residual.abs().sum())
            sq_sum += float(residual.square().sum())
            y_sum += float(truth.sum())
            y_sq_sum += float(truth.square().sum())
            count += int(valid.sum())
            if getattr(model, "scale_head", None) is not None and model.last_log_scale is not None:
                nll = masked_student_t_nll(preds, model.last_log_scale, targets, masks,
                                           getattr(model, "_selection_nu", 4.0))
                model._val_nll_sum = getattr(model, "_val_nll_sum", 0.0) + float(nll) * int(valid.sum())
    if count == 0:
        raise ValueError("Validation loader has no valid target nodes.")
    total = y_sq_sum - (y_sum * y_sum) / count
    return {"mae": abs_sum / count,
            "r2": (1.0 - sq_sum / total) if count >= 2 and total > 0 else None,
            "count": count}


def _cosine_warmup_lambda(total_steps: int, warmup_steps: int, min_ratio: float):
    """Linear warmup to 1, then cosine decay to ``min_ratio`` of the peak LR."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1))

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max(min_ratio, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + np.cos(np.pi * progress))

    return factor


@torch.no_grad()
def evaluate_val_mae(model: nn.Module, val_loader, device: torch.device) -> float:
    """
    Computes validation MAE across all active driver predictions.
    """
    model.eval()
    total_abs_err = 0.0
    total_samples = 0

    for batch in val_loader:
        batch_snaps, targets, masks = batch[:3]
        targets = targets.to(device)
        masks = masks.to(device)
        preds = model(batch_snaps)

        valid = masks.bool()
        if valid.any():
            diff = torch.abs(preds[valid] - targets[valid])
            total_abs_err += diff.sum().item()
            total_samples += int(valid.sum().item())
            if getattr(model, "scale_head", None) is not None and model.last_log_scale is not None:
                nll = masked_student_t_nll(preds, model.last_log_scale, targets, masks,
                                           getattr(model, "_selection_nu", 4.0))
                model._val_nll_sum = getattr(model, "_val_nll_sum", 0.0) + float(nll) * int(valid.sum())

    if total_samples == 0:
        raise ValueError("Validation loader has no valid target nodes.")
    return total_abs_err / total_samples


def train_model(model: nn.Module, train_loader, val_loader, config: dict, device: torch.device,
                *, resume_from: str | Path | None = None):
    """
    Train with the configured masked MAE, MSE, or Smooth L1 objective; select checkpoints by validation MAE.
    """
    t_cfg = config["train"]
    loss_name = str(t_cfg.get("loss", "mae")).casefold()
    loss_functions = {
        "mae": masked_l1_loss,
        "mse": masked_mse_loss,
        "smooth_l1": masked_smooth_l1_loss,
        "huber": masked_smooth_l1_loss,
        "student_t": None,
    }
    if loss_name not in loss_functions:
        raise ValueError("train.loss must be 'mae', 'mse', 'smooth_l1', or 'student_t'.")
    loss_function = loss_functions[loss_name]
    student_nu = float(t_cfg.get("student_t_nu", 4.0))
    if loss_name == "student_t":
        if getattr(model, "scale_head", None) is None:
            raise ValueError("train.loss='student_t' requires a model with a scale head (model.architecture='additive_v5').")

        def loss_function(preds, targets, masks):
            return masked_student_t_nll(preds, model.last_log_scale, targets, masks, student_nu)
    selection_metric = str(t_cfg.get("selection_metric", "val_mae"))
    if selection_metric not in ("val_mae", "val_nll"):
        raise ValueError("train.selection_metric must be 'val_mae' or 'val_nll'.")
    if selection_metric == "val_nll" and loss_name != "student_t":
        raise ValueError("train.selection_metric='val_nll' requires train.loss='student_t'.")
    if loss_name in ("smooth_l1", "huber") and "smooth_l1_beta" in t_cfg:
        primary_beta = float(t_cfg["smooth_l1_beta"])
        if not np.isfinite(primary_beta) or primary_beta <= 0:
            raise ValueError("train.smooth_l1_beta must be finite and positive.")

        def loss_function(preds, targets, masks, _beta=primary_beta):
            return masked_smooth_l1_loss(preds, targets, masks, beta=_beta)
    log_val_r2 = bool(t_cfg.get("log_val_r2", False))
    grad_accum_steps = int(t_cfg.get("grad_accum_steps", 1))
    if grad_accum_steps < 1:
        raise ValueError("train.grad_accum_steps must be a positive integer.")
    log_every_batches = t_cfg.get("log_every_batches", 10)
    if (isinstance(log_every_batches, bool) or not isinstance(log_every_batches, int)
            or log_every_batches <= 0):
        raise ValueError("train.log_every_batches must be a positive integer.")
    auxiliary_cfg = config.get("auxiliary", {})
    aux_enabled = bool(auxiliary_cfg.get("future_speed_enabled", False))
    aux_weight = float(auxiliary_cfg.get("future_speed_weight", 0.0)) if aux_enabled else 0.0
    aux_scale_kph = float(auxiliary_cfg.get("future_speed_scale_kph", 100.0))
    aux_beta = float(auxiliary_cfg.get("future_speed_smooth_l1_beta", 1.0))
    if aux_enabled:
        if not bool(getattr(model, "predict_future_speed", False)):
            raise ValueError("Future-speed auxiliary loss is enabled, but the model has no enabled future-speed head.")
        expected_horizon = int(config.get("data", {}).get("horizon", 0))
        model_horizon = int(getattr(model, "future_speed_horizon_steps", -1))
        if expected_horizon < 1 or model_horizon != expected_horizon:
            raise ValueError("Model future-speed horizon must equal data.horizon before training.")
        if aux_weight < 0 or not np.isfinite(aux_weight):
            raise ValueError("auxiliary.future_speed_weight must be finite and non-negative.")
        if aux_beta <= 0 or not np.isfinite(aux_beta):
            raise ValueError("auxiliary.future_speed_smooth_l1_beta must be finite and positive.")
    lr = float(t_cfg.get("lr", 0.001))
    wd = float(t_cfg.get("weight_decay", 0.0001))
    max_epochs = int(t_cfg.get("max_epochs", 100))
    patience = int(t_cfg.get("early_stopping_patience", 10))
    ckpt_path = Path(t_cfg.get("checkpoint_path", "best.pt"))
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = Path(t_cfg.get(
        "last_checkpoint_path",
        ckpt_path.with_name(f"{ckpt_path.stem}.last{ckpt_path.suffix}"),
    ))
    if resume_from is not None and Path(resume_from).resolve() == ckpt_path.resolve():
        raise ValueError("resume_from must point to a last-epoch checkpoint, not best.pt.")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    lr_scheduler_type = str(t_cfg.get("lr_scheduler", "none")).casefold()
    if lr_scheduler_type not in ("none", "plateau", "cosine"):
        raise ValueError("train.lr_scheduler must be 'none', 'plateau', or 'cosine'.")
    scheduler = None
    step_scheduler = None
    if lr_scheduler_type == "cosine":
        if len(train_loader) == 0:
            raise ValueError("Training loader is empty.")
        steps_per_epoch = int(np.ceil(len(train_loader) / grad_accum_steps))
        warmup_epochs = int(t_cfg.get("warmup_epochs", 0))
        min_lr = float(t_cfg.get("lr_scheduler_min_lr", 1e-5))
        if min_lr < 0 or min_lr > lr:
            raise ValueError("train.lr_scheduler_min_lr must be within [0, train.lr].")
        step_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, _cosine_warmup_lambda(steps_per_epoch * max_epochs,
                                             steps_per_epoch * warmup_epochs,
                                             (min_lr / lr) if lr > 0 else 0.0))
        scheduler = step_scheduler
    elif lr_scheduler_type == "plateau":
        scheduler_patience = int(t_cfg.get("lr_scheduler_patience", 2))
        scheduler_factor = float(t_cfg.get("lr_scheduler_factor", 0.5))
        scheduler_min_lr = float(t_cfg.get("lr_scheduler_min_lr", 1e-5))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_factor,
            patience=scheduler_patience,
            min_lr=scheduler_min_lr,
        )

    if len(train_loader) == 0:
        raise ValueError("Training loader is empty.")
    if len(val_loader) == 0:
        raise ValueError("Validation loader is empty; early stopping needs held-out validation data.")
    scaler = getattr(train_loader.dataset, "feature_scaler", None)
    edge_scaler = getattr(train_loader.dataset, "edge_feature_scaler", None)
    resume_signature = _resume_signature(model, train_loader, val_loader, config)
    if resume_from is not None and resume_signature["data_sha256"] is None:
        raise ValueError("Cannot resume: train/validation datasets do not expose fingerprintable sample records.")

    best_val_mae = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []
    first_epoch = 1
    run_id = uuid.uuid4().hex
    best_checkpoint_state = None

    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        if checkpoint.get("checkpoint_kind") != "last_epoch" or checkpoint.get("format_version") != 2:
            raise ValueError("Resume file is not a supported complete-epoch training checkpoint.")
        if checkpoint.get("resume_signature") != resume_signature:
            raise ValueError(
                "Resume checkpoint config, train/validation data, scaler, or model shape does not match."
            )
        completed_epoch = int(checkpoint.get("completed_epoch", 0))
        if completed_epoch < 1 or completed_epoch > max_epochs:
            raise ValueError("Resume checkpoint epoch is outside the configured training budget.")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best_val_mae = float(checkpoint["best_val_mae"])
        best_epoch = int(checkpoint["best_epoch"])
        patience_counter = int(checkpoint["patience_counter"])
        history = list(checkpoint["history"])
        run_id = checkpoint.get("run_id")
        best_checkpoint_state = checkpoint.get("best_checkpoint_state")
        if not run_id or not isinstance(best_checkpoint_state, dict):
            raise ValueError("Resume checkpoint is missing its run identity or recoverable best state.")
        if len(history) != completed_epoch:
            raise ValueError("Resume checkpoint history does not match its completed epoch.")
        if checkpoint.get("best_checkpoint_path") != str(ckpt_path.resolve()):
            raise ValueError("Resume checkpoint points to a different best-checkpoint path.")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Best checkpoint from the interrupted run is missing: {ckpt_path}")
        best_checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        disk_best_epoch = int(best_checkpoint.get("epoch", -1))
        if (best_checkpoint.get("resume_signature") != resume_signature
                or best_checkpoint.get("run_id") != run_id):
            raise ValueError("Best checkpoint does not match the last-epoch resume state.")
        if disk_best_epoch == completed_epoch + 1:
            # Crash after atomically replacing best.pt but before committing the
            # same epoch's last checkpoint. Roll best.pt back to the best state
            # known to the last fully committed epoch, then replay this epoch.
            if (int(best_checkpoint_state.get("epoch", -1)) != best_epoch
                    or best_checkpoint_state.get("resume_signature") != resume_signature
                    or best_checkpoint_state.get("run_id") != run_id):
                raise ValueError("Last checkpoint cannot recover the ahead-of-resume best checkpoint.")
            _atomic_torch_save(best_checkpoint_state, ckpt_path)
        elif disk_best_epoch != best_epoch:
            raise ValueError("Best checkpoint epoch is inconsistent with the last-epoch resume state.")
        _restore_rng_state(checkpoint["rng_state"], train_loader, val_loader)
        first_epoch = completed_epoch + 1
        if patience_counter >= patience:
            first_epoch = max_epochs + 1
        logger.info("Resuming after complete epoch %d from %s (best Val MAE %.6f s)",
                    completed_epoch, resume_path, best_val_mae)

    if device.type == "cuda":
        logger.info(f"[*] CUDA IS AVAILABLE & ACTIVE! Utilizing GPU: {torch.cuda.get_device_name(0)} (Max epochs: {max_epochs}, Patience: {patience})...")
    else:
        logger.info(f"[*] Running on CPU (CUDA unavailable). (Max epochs: {max_epochs}, Patience: {patience})...")

    total_batches_per_epoch = len(train_loader)
    total_training_batches = max(0, max_epochs - first_epoch + 1) * total_batches_per_epoch
    completed_training_batches = 0
    run_started_at = time.perf_counter()
    logger.info("Training progress: epochs %d-%d of %d, %d batches/epoch, log every %d batches, device=%s",
                first_epoch, max_epochs, max_epochs, total_batches_per_epoch,
                log_every_batches, device)

    for epoch in range(first_epoch, max_epochs + 1):
        model.train()
        epoch_started_at = time.perf_counter()
        epoch_loss = 0.0
        num_batches = 0
        primary_loss_sum = 0.0
        primary_valid_count = 0
        online_abs_error_sum = 0.0
        online_target_count = 0
        aux_loss_sum = 0.0
        aux_valid_count = 0

        for batch_index, batch in enumerate(train_loader, start=1):
            if aux_enabled:
                if len(batch) != 5:
                    raise ValueError("Future-speed auxiliary loss is enabled, but loader batches lack auxiliary targets; rebuild the dataset/cache.")
                batch_snaps, targets, masks, aux_targets, aux_masks = batch
            else:
                batch_snaps, targets, masks = batch[:3]
            targets = targets.to(device)
            masks = masks.to(device)

            if (batch_index - 1) % grad_accum_steps == 0:
                optimizer.zero_grad()
            if aux_enabled:
                output = model(batch_snaps, return_aux=True)
                if (not isinstance(output, tuple) or len(output) != 2
                        or not isinstance(output[1], dict) or "future_speed" not in output[1]):
                    raise ValueError("Auxiliary model must return (main_prediction, {'future_speed': tensor}) when return_aux=True.")
                preds, aux_outputs = output
                aux_preds = aux_outputs["future_speed"]
                if aux_preds.shape != aux_targets.shape:
                    raise ValueError("Future-speed head horizon/node dimensions do not match dataset labels.")
                primary_loss = loss_function(preds, targets, masks)
                aux_loss = masked_auxiliary_speed_loss(
                    aux_preds, aux_targets.to(device), aux_masks.to(device), aux_scale_kph, aux_beta
                )
                loss = primary_loss + aux_weight * aux_loss
                aux_valid = aux_masks.to(device).bool() & torch.isfinite(aux_targets.to(device))
                scalar_stats = [
                    loss.detach(), primary_loss.detach(), masks.bool().sum().to(dtype=loss.dtype),
                    aux_loss.detach(), aux_valid.sum().to(dtype=loss.dtype),
                ]
            else:
                preds = model(batch_snaps)
                primary_loss = loss_function(preds, targets, masks)
                loss = primary_loss
                scalar_stats = [
                    loss.detach(), primary_loss.detach(), masks.bool().sum().to(dtype=loss.dtype),
                ]

            # Immutable Law 9 / Failure Case: NaN Guard
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"NaN or Inf loss encountered at epoch {epoch}! Check feature scaling in M5."
                )

            valid_primary = masks.to(device).bool() & torch.isfinite(targets.to(device))
            online_abs = torch.where(
                valid_primary, (preds - targets.to(device)).abs(), torch.zeros_like(preds)
            ).sum()
            online_count = valid_primary.sum().to(dtype=loss.dtype)

            (loss / grad_accum_steps if grad_accum_steps > 1 else loss).backward()
            step_now = (batch_index % grad_accum_steps == 0) or (batch_index == total_batches_per_epoch)
            if step_now:
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError(f"Non-finite gradient for {name} at epoch {epoch}.")
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                if step_scheduler is not None:
                    step_scheduler.step()

            # Transfer only detached scalar diagnostics; never retain graph tensors.
            stats = torch.stack(scalar_stats).cpu().tolist()
            batch_objective, batch_primary_loss, batch_primary_count = stats[:3]
            epoch_loss += batch_objective
            num_batches += 1
            primary_loss_sum += batch_primary_loss * int(batch_primary_count)
            primary_valid_count += int(batch_primary_count)
            online_abs_error_sum += float(online_abs.detach().cpu())
            online_target_count += int(online_count.detach().cpu())
            if aux_enabled:
                batch_aux_loss, batch_aux_count = stats[3:]
                aux_loss_sum += batch_aux_loss * int(batch_aux_count)
                aux_valid_count += int(batch_aux_count)
            completed_training_batches += 1

            if (batch_index == 1 or batch_index % log_every_batches == 0
                    or batch_index == total_batches_per_epoch):
                elapsed = time.perf_counter() - run_started_at
                remaining_batches = max(0, total_training_batches - completed_training_batches)
                eta_seconds = (elapsed / completed_training_batches * remaining_batches
                               if completed_training_batches else 0.0)
                epoch_elapsed = max(time.perf_counter() - epoch_started_at, 1e-9)
                running_primary = primary_loss_sum / max(primary_valid_count, 1)
                throughput = primary_valid_count / epoch_elapsed
                primary_unit = "s²" if loss_name == "mse" else "s"
                progress = (
                    f"Epoch {epoch:03d}/{max_epochs:03d} batch {batch_index:04d}/"
                    f"{total_batches_per_epoch:04d} | objective={batch_objective:.6f}"
                    f" | primary {loss_name}={batch_primary_loss:.6f} {primary_unit}"
                    f" (running sample-weighted={running_primary:.6f} {primary_unit}, "
                    f"valid={primary_valid_count})"
                )
                if aux_enabled:
                    running_aux = aux_loss_sum / max(aux_valid_count, 1)
                    progress += (
                        f" | aux SmoothL1={batch_aux_loss:.6f} normalized"
                        f" (weighted={aux_weight * batch_aux_loss:.6f}, "
                        f"running sample-weighted={running_aux:.6f}, valid={aux_valid_count})"
                    )
                progress += (
                    f" | LR={optimizer.param_groups[0]['lr']:.6g}"
                    f" | valid_targets/s={throughput:.2f}"
                    f" | elapsed={elapsed:.1f}s ETA~{eta_seconds:.1f}s"
                )
                logger.info(progress)

        avg_train_loss = epoch_loss / max(num_batches, 1)
        train_online_mae = online_abs_error_sum / max(online_target_count, 1)
        train_elapsed = time.perf_counter() - epoch_started_at
        logger.info("Epoch %03d/%03d validation started after %.1fs of training.",
                    epoch, max_epochs, train_elapsed)
        validation_started_at = time.perf_counter()
        model._selection_nu = student_nu
        model._val_nll_sum = 0.0
        if log_val_r2:
            val_metrics = evaluate_val_metrics(model, val_loader, device)
            val_mae = float(val_metrics["mae"])
            val_r2 = val_metrics["r2"]
            val_count = val_metrics["count"]
        else:
            val_mae = evaluate_val_mae(model, val_loader, device)
            val_r2 = None
            val_count = None
        val_nll = None
        if selection_metric == "val_nll":
            count = val_count or max(1, sum(int(b[2].bool().sum()) for b in val_loader))
            val_nll = model._val_nll_sum / count
        selection_value = val_nll if selection_metric == "val_nll" else val_mae
        validation_elapsed = time.perf_counter() - validation_started_at
        if not np.isfinite(val_mae):
            raise FloatingPointError(f"Non-finite validation MAE at epoch {epoch}.")
        if log_val_r2:
            logger.info("Epoch %03d/%03d validation complete: Val MAE=%.6f s | Val R2 (diagnostic)=%s in %.1fs.",
                        epoch, max_epochs, val_mae,
                        "n/a" if val_r2 is None else f"{val_r2:.4f}", validation_elapsed)
        else:
            logger.info("Epoch %03d/%03d validation complete: Val MAE=%.6f s in %.1fs.",
                        epoch, max_epochs, val_mae, validation_elapsed)

        current_lr = float(optimizer.param_groups[0]["lr"])
        history_entry = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "train_online_mae": train_online_mae,
            "val_mae": val_mae,
        }
        if log_val_r2:
            history_entry["val_r2"] = val_r2
        if val_nll is not None:
            history_entry["val_nll"] = val_nll
        if lr_scheduler_type != "none":
            history_entry["lr"] = current_lr
        aero_coefficients = (model.aero_coefficients()
                             if callable(getattr(model, "aero_coefficients", None)) else None)
        if aero_coefficients:
            for key in ("corner_loss_a", "straight_gain_b", "drs_gain_d", "decay_k"):
                history_entry[f"aero_{key}"] = aero_coefficients[key]
        history.append(history_entry)

        train_unit = ("weighted objective" if aux_enabled else
                      ("s" if loss_name in ("mae", "smooth_l1", "huber") else "s²"))
        train_label = "SmoothL1" if loss_name in ("smooth_l1", "huber") else ("L1" if loss_name == "mae" else "MSE")
        lr_suffix = f" | LR: {current_lr:.6f}" if lr_scheduler_type != "none" else ""
        logger.info(f"Epoch {epoch:03d} | Train {train_label}: {avg_train_loss:.4f} {train_unit}"
                    f" | train-mode online MAE: {train_online_mae:.4f} s"
                    f" | Val MAE: {val_mae:.4f} s{lr_suffix}")

        # Early stopping and checkpointing
        if selection_value < best_val_mae:
            checkpoint_updated = True
            best_val_mae = selection_value
            best_epoch = epoch
            patience_counter = 0
            checkpoint = {
                "format_version": 1,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mae": val_mae,
                "config": config,
                "resume_signature": resume_signature,
                "run_id": run_id,
                "feature_scaler": ({"mean_": scaler.mean_.tolist(),
                                    "scale_": scaler.scale_.tolist(),
                                    "var_": scaler.var_.tolist(),
                                    "n_features_in_": int(scaler.n_features_in_)}
                                   if scaler is not None and hasattr(scaler, "mean_") else None),
                "edge_feature_scaler": edge_scaler.metadata() if edge_scaler is not None else None,
            }
            if log_val_r2:
                checkpoint["val_r2"] = val_r2
            if aero_coefficients:
                checkpoint["aero_coefficients"] = aero_coefficients
            if selection_metric != "val_mae":
                checkpoint["selection_metric"] = selection_metric
                checkpoint["selection_value"] = selection_value
            if scheduler is not None:
                checkpoint["scheduler_state_dict"] = scheduler.state_dict()
            best_checkpoint_state = copy.deepcopy(checkpoint)
            _atomic_torch_save(checkpoint, ckpt_path)
            logger.info(f"[*] Best model updated. Saved checkpoint to {ckpt_path} (Val MAE: {val_mae:.4f} s)")
        else:
            checkpoint_updated = False
            patience_counter += 1

        if scheduler is not None and step_scheduler is None:
            scheduler.step(selection_value)

        primary_epoch_loss = primary_loss_sum / max(primary_valid_count, 1)
        primary_unit = "s²" if loss_name == "mse" else "s"
        epoch_summary = (
            f"Epoch {epoch:03d}/{max_epochs:03d} summary | train objective={avg_train_loss:.6f}"
            f" | sample-weighted primary {loss_name}={primary_epoch_loss:.6f} {primary_unit}"
            f" ({primary_valid_count} valid targets)"
            f" | Val MAE={val_mae:.6f} s | train={train_elapsed:.1f}s"
            f" validation={validation_elapsed:.1f}s"
            f" | LR={current_lr:.6g} | best checkpoint={'updated' if checkpoint_updated else 'unchanged'}"
        )
        if aux_enabled:
            mean_aux_loss = aux_loss_sum / max(aux_valid_count, 1)
            epoch_summary += (f" | sample-weighted aux SmoothL1={mean_aux_loss:.6f} normalized"
                              f" ({aux_valid_count} valid auxiliary labels, "
                              f"weighted={aux_weight * mean_aux_loss:.6f})")
        logger.info(epoch_summary)

        # Persist only at complete-epoch boundaries. This file is separate from
        # best.pt so a restart can continue Adam and early stopping exactly.
        last_checkpoint = {
            "format_version": 2,
            "checkpoint_kind": "last_epoch",
            "completed_epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_mae": best_val_mae,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "history": history,
            "best_checkpoint_path": str(ckpt_path.resolve()),
            "resume_signature": resume_signature,
            "run_id": run_id,
            "best_checkpoint_state": best_checkpoint_state,
            "rng_state": _capture_rng_state(train_loader, val_loader),
        }
        if scheduler is not None:
            last_checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        _atomic_torch_save(last_checkpoint, last_ckpt_path)
        if patience_counter >= patience:
            logger.info(f"Early stopping triggered after {epoch} epochs (Best Val MAE: {best_val_mae:.4f} s).")
            break

    history_path = Path(t_cfg.get("history_path", ckpt_path.parent / "training_history.csv"))
    history_path.parent.mkdir(parents=True, exist_ok=True)
    if history:
        fieldnames = ["epoch", "train_loss", "train_online_mae", "val_mae"]
        if any("lr" in row for row in history):
            fieldnames.append("lr")
        # Older resumed histories may lack the diagnostic columns.
        extra = sorted({key for row in history for key in row} - set(fieldnames))
        fieldnames.extend(extra)
        with history_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(history)
    if not np.isfinite(best_val_mae):
        # A resume from an already completed budget can return its prior score.
        if resume_from is None or best_epoch == 0:
            raise RuntimeError("Training did not produce a finite validation score; no usable checkpoint was saved.")
    logger.info("Training finished: best Val MAE=%.6f s at epoch %d; history=%s",
                best_val_mae, best_epoch, history_path)
    return best_val_mae, history


if __name__ == "__main__":
    from dataset import create_dataloaders
    cfg = load_config()
    proc_dir = Path(cfg["session"]["processed_dir"])
    logger.info("M7 train module ready.")
