from pathlib import Path
from datetime import datetime
import gc
import os
import logging

log = logging.getLogger(__name__)

import torch
from torch.utils.data import DataLoader
from omegaconf import DictConfig, ListConfig, OmegaConf
import hydra
from hydra.utils import get_original_cwd
from hydra.core.hydra_config import HydraConfig

from src.model.model import get_model
from src.dataset.dataset import get_dataset
from src.dataset.collator import get_collator
from src.utils.hierarchy import get_hierarchy
from src.utils.criterion import get_criterion
from src.utils.postprocess import get_postprocess
from src.utils.evaluation import EvaluationConfusionMatrix
from trainer import Trainer


# Per-process token appended to the Hydra output dir so concurrent runs never
# share a checkpoint directory. Must be registered at import time.
OmegaConf.register_new_resolver("uid", lambda *_: str(os.getpid()), replace=True)

# Make DDP/NCCL collectives error out after a timeout instead of hanging forever.
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")


def _parse_devices(devices):
    """Parses `devices` into a list of GPU indices.

    - [0, 1] / "0,1,2" / "0 1 2" -> comma/space-separated list (safe for 2-digit indices)
    - 4567                       -> [4,5,6,7]  (legacy: concatenated single-digit indices)
    - 5 / [5]                    -> [5]
    Note: a single 2-digit value (e.g., 10) is parsed as [1,0] under the legacy
    rule; pass GPU 10 alone as a comma form ("10,") or a list.
    """
    if isinstance(devices, (list, tuple, ListConfig)):
        return [int(d) for d in devices]
    s = str(devices).strip().strip("[]")
    if "," in s:
        return [int(x) for x in s.split(",") if x.strip()]
    if " " in s:
        return [int(x) for x in s.split() if x.strip()]
    return [int(c) for c in s]


@hydra.main(version_base="1.1", config_name="main", config_path='config')
def main(cfg: DictConfig) -> None:
    """Training/evaluation entry point. Assembles the hierarchy/model/data/trainer from the Hydra config."""
    torch.set_float32_matmul_precision('medium')
    # Derive the per-GPU batch size from the device count; absolutize paths.
    device_list = _parse_devices(cfg.devices)
    cfg.trainer.devices = device_list
    cfg.data.batch_size = cfg.data.total_batch_size // len(device_list)
    cfg.data.data_dir = f"{get_original_cwd()}/{cfg.data.data_dir}"
    cfg.data.cache_dir = f"{get_original_cwd()}/{cfg.data.cache_dir}"

    # Build the label hierarchy and record label counts in the config.
    hierarchy = get_hierarchy(cfg.hierarchy)
    cfg.num_labels = len(hierarchy.label2idx)
    cfg.num_target_labels = len(hierarchy.target_labels)

    # Create the model/loss/postprocessor/evaluation objects.
    model = get_model(cfg, hierarchy)
    criterion = get_criterion(cfg)
    postprocessor = get_postprocess(cfg, hierarchy)
    evaluation = EvaluationConfusionMatrix(cfg.dataset_name, hierarchy.target_metric_mask)

    dataset_cls = get_dataset(cfg.model.dataset_cls)

    # Evaluation (val/test) loaders default to 0 workers (safest with DDP+NCCL);
    # setting eval_dataloader_num_workers > 0 uses spawn+persistent workers.
    eval_num_workers = getattr(cfg.data, "eval_dataloader_num_workers", 0)
    eval_loader_kwargs = {"num_workers": eval_num_workers}
    if eval_num_workers > 0:
        eval_loader_kwargs["persistent_workers"] = True
        eval_loader_kwargs["multiprocessing_context"] = "spawn"

    if cfg.do_train:
        # Build the train/validation dataloaders.
        train_dataset = dataset_cls(cfg, stage="TRAIN", hierarchy=hierarchy)
        val_dataset = dataset_cls(cfg, stage="VAL", hierarchy=hierarchy)
        collator = get_collator(cfg.model.collator_cls, train_dataset.num_labels)
        model.collator = collator
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=cfg.data.batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=cfg.data.dataloader_num_workers,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=cfg.data.batch_size,
            collate_fn=collator,
            **eval_loader_kwargs,
        )

    if cfg.do_test:
        # Build the test dataloader.
        test_dataset = dataset_cls(cfg, stage="TEST", hierarchy=hierarchy)
        collator = get_collator(cfg.model.collator_cls, test_dataset.num_labels)
        model.collator = collator
        # Evaluation batch size: prefer eval_batch_size if set, else the training batch size.
        eval_batch_size = getattr(cfg.data, "eval_batch_size", None) or cfg.data.batch_size
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=eval_batch_size,
            collate_fn=collator,
            **eval_loader_kwargs,
        )

    # Logger setup (wandb or a dummy logger when not training).
    loggers = None
    with_logger = hasattr(cfg.logger, 'save_dir')
    if not with_logger or not cfg.do_train:
        loggers = [0]
        cfg.logger.name = cfg.name
        log_dir = Path(get_original_cwd() + "/logs")
    else:
        cfg.logger.name = cfg.name
        log_dir = Path(get_original_cwd(), cfg.logger.save_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        cfg,
        **cfg.trainer,
        criterion=criterion,
        postprocessor=postprocessor,
        evaluation=evaluation,
        loggers=loggers,
    )
    # Save the run config to a file (for reproducibility), together with the logger id.
    try:
        if with_logger:
            cfg.logger_id = trainer.fabric.logger.experiment.id
        else:
            cfg.logger_id = str(trainer.seed)
        save_config(cfg)
    except Exception as e:
        log.warning(f"Failed to save run config: {e}")

    if trainer.fabric.is_global_zero:
        log.info("=" * 70)
        log.info("CONFIGURATION")
        log.info("=" * 70)
        log.info(OmegaConf.to_yaml(cfg))
        log.info("=" * 70)

    if cfg.do_train:
        trainer.fit(model, train_dataloader, val_dataloader, cfg.ckpt_path)

    if cfg.do_test:
        # Right after training, test with that model; otherwise load a checkpoint.
        if cfg.do_train:
            trainer.test(model, test_dataloader, None)
        elif cfg.ckpt_path is not None:
            trainer.test(model, test_dataloader, cfg.ckpt_path)
        else:
            # Look up the best checkpoint in the checkpoint directory and test it.
            # trainer.save() stores checkpoints flat inside checkpoint_dir, so
            # search the same location.
            ckpt_dir = Path(cfg.checkpoint.checkpoint_dir)
            ckpts = [p for p in ckpt_dir.glob("*.ckpt") if not p.name.startswith("last")]
            if not ckpts:
                ckpts = list(ckpt_dir.glob("*.ckpt"))
            if ckpts:
                # Filenames are "{monitor}-{value}-ep-...", so the last one in sort
                # order has the best score.
                best_ckpt_path = sorted(ckpts)[-1]
                log.info(f"Testing best checkpoint: {best_ckpt_path}")
                trainer.test(model, test_dataloader, best_ckpt_path)
            else:
                log.warning(f"No checkpoint (.ckpt) found in {ckpt_dir}; skipping test.")

    gc.collect()


def save_config(cfg: DictConfig):
    """Saves the config/overrides used for this run into a timestamped directory (for reproducibility)."""
    now = datetime.now()
    config_dir = Path("config/run_logs/", cfg.dataset_name, cfg.name, f"{now:%Y-%m-%d-%H%M%S}-{os.getpid()}")
    config_dir = get_original_cwd() / config_dir
    config_dir.mkdir(parents=True, exist_ok=True)

    config_file = config_dir / "config.yaml"
    config_file.write_text(OmegaConf.to_yaml(cfg))
    hydra_file = config_dir / "hydra.yaml"
    hydra_file.write_text(OmegaConf.to_yaml(HydraConfig.instance().cfg))
    overrides_file = config_dir / "overrides.yaml"
    overrides_file.write_text(OmegaConf.to_yaml(HydraConfig.get().overrides.task))


if __name__ == "__main__":
    main()
