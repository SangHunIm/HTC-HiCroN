import math
import random
import logging

from pathlib import Path, PosixPath
from collections.abc import Mapping
from typing import Any, Iterable, List, Optional, Union

import numpy as np
import torch

from tqdm import tqdm
import wandb
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader
from transformers.optimization import get_linear_schedule_with_warmup, get_constant_schedule_with_warmup
import lightning as L
from lightning.fabric.accelerators import Accelerator
from lightning.fabric.loggers import Logger
from lightning.fabric.strategies import Strategy, SingleDeviceStrategy
from lightning.fabric.strategies.ddp import DDPStrategy
from lightning_utilities.core.apply_func import apply_to_collection

from omegaconf import DictConfig, OmegaConf

torch.serialization.add_safe_globals([PosixPath])

log = logging.getLogger(__name__)

class Trainer:
    def __init__(
        self,
        cfg: DictConfig,
        accelerator: Union[str, Accelerator] = "auto",
        strategy: Union[str, Strategy] = "auto",
        precision: Union[str, int] = "32-true",
        max_epochs: Optional[int] = 1000,
        max_steps: Optional[int] = None,
        grad_accum_steps: int = 1,
        validation_frequency: Union[float, int] = 1,
        use_distributed_sampler: bool = True,
        gradient_clip_val: float = 1.0,
        deterministic: bool = False,
        benchmark: bool = False,
        seed: int = -1,
        log_skip: int = 0,
        devices: Union[List[int], str, int] = "auto",
        plugins: Optional[Union[str, Any]] = None,
        callbacks: Optional[Union[List[Any], Any]] = None,
        loggers: Optional[Union[Logger, List[Logger]]] = None,
        criterion=None,
        postprocessor=None,
        evaluation=None,
    ) -> None:
        """Custom trainer built on Lightning Fabric.

        Directly implements multi-GPU (DDP) distributed training, gradient
        accumulation, mixed precision, checkpointing, and the validation/test
        loops. The model's forward is used for loss computation and its
        inference for recursive sub-hierarchy decoding (evaluation).

        Main arguments:
            cfg: full experiment config (DictConfig)
            accelerator/strategy/precision/devices: hardware, distribution, and precision setup
            max_epochs/max_steps/grad_accum_steps: training length / accumulation steps
            validation_frequency: validation interval (int = per epoch, float = step fraction)
            gradient_clip_val: gradient clipping threshold
            seed: random seed (-1 draws a random one)
            criterion/postprocessor/evaluation: loss/postprocess/metric objects
            loggers: loggers (None auto-creates a wandb logger)
        """
        self.cfg = cfg
        if strategy == "ddp_find_unused_parameters_true":
            strategy = DDPStrategy(find_unused_parameters=True)
        if len(cfg.trainer.devices) == 1:
            strategy = SingleDeviceStrategy(device=cfg.trainer.devices[0])
        if loggers is None:
            wandb.finish()
            loggers = WandbLogger(**cfg.logger, group=cfg.dataset_name)
            loggers.experiment.define_metric("global_step")
            loggers.experiment.define_metric("*", step_metric="global_step")

        self.fabric = L.Fabric(
            accelerator=accelerator,
            strategy=strategy,
            devices=devices,
            precision=precision,
            plugins=plugins,
            callbacks=callbacks,
            loggers=loggers,
        )

        self.fabric.launch()

        if self.fabric.is_global_zero:
            self.setup_directories()

        self.criterion = criterion
        self.postprocessor = postprocessor
        self.evaluation = evaluation

        self.max_epochs = max_epochs
        self.max_steps = max_steps
        self.grad_accum_steps = grad_accum_steps
        self.validation_frequency = validation_frequency
        self.use_distributed_sampler = use_distributed_sampler
        self.gradient_clip_val = gradient_clip_val

        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = benchmark
        self.seed = seed
        self.set_seed()
        self.log_skip = log_skip

        self.global_step = 0
        self.current_epoch = 0
        self.val_count = 0
        self.should_stop = False
        self._current_train_return: Union[torch.Tensor, Mapping[str, Any]] = {}
        self._current_val_return: Optional[Union[torch.Tensor, Mapping[str, Any]]] = {}

        self.checkpoint_dir = cfg.checkpoint.checkpoint_dir
        self._train_monitor_logs = {}
        self._train_monitor_best = {}
        for monitor, mode in zip(cfg.checkpoint.monitor, cfg.checkpoint.mode):
            self._train_monitor_logs[monitor] = [
                {
                    "steps" : -1,
                    "epoch" : -1,
                    "value" : -1 if mode=="max" else torch.inf,
                    "mode" : mode
                }
            ]
            self._train_monitor_best[monitor] = {
                                                "path":"",
                                                "value" : -1 if mode=="max" else torch.inf
                                                }
        self._train_monitor_best['last'] = {"path":""}
        self._val_metric_returns = []
        if loggers is not None:
            self.save_hyperparameters()

    def setup_directories(self):
        """Creates the checkpoint/log directories."""
        Path(self.cfg.checkpoint.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        # Guard against configs without save_dir (e.g., logger=default).
        save_dir = getattr(self.cfg.logger, 'save_dir', None)
        if save_dir is not None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)

    def set_seed(self):
        if self.seed == -1:
            self.seed = random.randint(np.iinfo(np.uint32).min, np.iinfo(np.uint32).max)
        seed_tensor = torch.tensor(self.seed)
        seed_tensor = self.fabric.broadcast(seed_tensor, src=0)
        self.seed = seed_tensor.item()
        self.fabric.seed_everything(self.seed)


    def save_hyperparameters(self):
        if hasattr(self.fabric.logger, "log_hyperparams"):
            flat = {"seed": self.seed}
            for section in ("model", "data", "optim", "trainer", "hierarchy"):
                if hasattr(self.cfg, section):
                    resolved = OmegaConf.to_container(self.cfg[section], resolve=True)
                    flat.update(self._flatten_cfg(resolved, prefix=section))
            # consistancy with last logging filter
            flat["dataset"]=flat["data.dataset"]
            self.fabric.logger.log_hyperparams(flat)

    def _flatten_cfg(self, d, prefix=""):
        """Flatten nested dict into dot-separated keys."""
        flat = {}
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                flat.update(self._flatten_cfg(v, key))
            else:
                flat[key] = v
        return flat


    def configure_optimizers(
        self,
        model: torch.nn.Module,
        num_training_samples: int
    ) -> dict:
        """AdamW with linear warmup-decay ("wl"), following Suppl., "Optimization"."""
        param_optimizer = list(model.named_parameters())
        no_decay = [
                    "bias", "LayerNorm.weight",
                    # "norm.weight", #? torch.nn.TransformerDecoder
                    # "norm1.weight", "norm2.weight", "norm3.weight", #? torch.nn.TransformerDecoderLayer
                    ]
        optimizer_grouped_parameters = [
            {"params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
            "weight_decay": self.cfg.optim.weight_decay},
            {"params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0}
        ]
        optimizer = torch.optim.AdamW(
                        params=optimizer_grouped_parameters,
                        lr=self.cfg.optim.lr,
                        eps=self.cfg.optim.adam_epsilon,
                    )

        scheduler_name = self.cfg.optim.lr_scheduler
        self.num_training_steps = math.ceil(num_training_samples/self.cfg.data.total_batch_size)
        total_training_steps = self.num_training_steps*self.cfg.trainer.max_epochs
        num_warmup_steps = total_training_steps*self.cfg.optim.warmup_ratio
        self.fabric.print(f"num_warmup_steps : {num_warmup_steps}")
        if scheduler_name == "c":
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                            optimizer,
                            milestones=self.cfg.optim.lr_drop_milestones,
                            gamma=self.cfg.optim.lr_drop_gamma,
                        )
        elif scheduler_name == "oc":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                self.cfg.optim.lr,
                total_steps=total_training_steps
            )
        elif scheduler_name == "wl":     ## /\\
            scheduler = get_linear_schedule_with_warmup(
                optimizer, num_warmup_steps, total_training_steps
            )
        elif scheduler_name == "wc":     ## /-
            scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps)
        else:
            self.fabric.print("No scheduler_fn")
            scheduler = None
        return optimizer, scheduler


    def fit(
        self,
        model: torch.nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        ckpt_path: Optional[str] = None,
        with_logger: bool = True
    ) -> None:
        """Training entry point: configures the optimizer/scheduler and runs the epoch loop of training/validation."""
        model.train()
        self.fabric.launch()
        optimizer, scheduler = self.configure_optimizers(
            model, train_loader.dataset.total_dataset_size
        )
        assert optimizer is not None
        model, optimizer = self.fabric.setup(model, optimizer)
        if hasattr(model, "mark_forward_method"):
            model.mark_forward_method("inference")

        # assemble state (current epoch and global step will be added in save)
        # The scheduler must always be part of the state so it is saved/restored and
        # the LR schedule is not reset on resume.
        state = {"model": model, "optim": optimizer, "scheduler": scheduler}

        # load last checkpoint if available
        if ckpt_path is not None:
            self.load(state, ckpt_path, with_logger)

            # check if we even need to train here
            if self.max_epochs is not None and self.current_epoch >= self.max_epochs:
                self.should_stop = True
        print(self.seed)
        self.set_seed()

        # setup dataloaders
        train_loader = self.fabric.setup_dataloaders(train_loader, use_distributed_sampler=self.use_distributed_sampler)
        if val_loader is not None:
            val_loader = self.fabric.setup_dataloaders(val_loader, use_distributed_sampler=self.use_distributed_sampler)

        while not self.should_stop:
            self.current_epoch += 1
            self.train_loop(
                model,
                optimizer,
                train_loader,
                val_loader,
                scheduler=scheduler
            )

            if self.should_validate_after_epoch:
                self.val_loop(state, val_loader)

            # stopping condition on epoch level
            if self.max_epochs is not None and self.current_epoch >= self.max_epochs:
                self.should_stop = True

        self.save(state, 'last')

        # reset for next fit call
        self.should_stop = False


    def _log(self, metrics, step=None):
        """Logs only when the logger is a real one (no-op for the dummy logger [0] used with logger=default)."""
        if hasattr(self.fabric.logger, "log_metrics"):
            self.fabric.log_dict(metrics, step=step)

    def train_loop(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    ) -> None:
        """One training epoch: updates the curriculum negative sampling ratio, iterates over chunks, and handles gradient accumulation."""
        #self.fabric.call("on_train_epoch_start")

        # Update dynamic negative sampling ratio if supported by dataset
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(self.current_epoch, self.max_epochs)
            if self.fabric.is_global_zero and hasattr(train_loader.dataset, "neg_sampling_ratio"):
                self._log({"neg_sampling_ratio": train_loader.dataset.neg_sampling_ratio, "global_step": self.global_step}, step=self.global_step)

        for i in range(train_loader.dataset.chunk_count):
            iterable = self.progbar_wrapper(
                train_loader,
                total=len(train_loader),
                desc=f"Ep{self.current_epoch}.{str(i).zfill(2)}"
            )
            total_tgt_input_ids = 0
            for batch_idx, batch in enumerate(iterable):
                #check length of sub-hierarchy sequence
                total_tgt_input_ids += ((batch['tgt_input_ids'] !=0).sum(1).sum() / batch['tgt_input_ids'].size(0))

                # end epoch if stopping training completely or max batches for this epoch reached
                if self.should_stop:
                    #self.fabric.call("on_train_epoch_end")
                    return

                #self.fabric.call("on_train_batch_start", batch, batch_idx)

                # check if optimizer should step in gradient accumulation
                should_optim_step = (batch_idx + 1) % self.grad_accum_steps == 0
                if should_optim_step:
                    # currently only supports a single optimizer
                    #self.fabric.call("on_before_optimizer_step", optimizer, 0)

                    # optimizer step runs train step internally through closure
                    self.training_step(model=model, batch=batch, batch_idx=batch_idx)

                    self.fabric.clip_gradients(model,
                                               optimizer,
                                               max_norm=self.gradient_clip_val,
                                               error_if_nonfinite=False)
                    optimizer.step()
                    # optimizer.step(partial(self.training_step, model=model, batch=batch, batch_idx=batch_idx))
                    #self.fabric.call("on_before_zero_grad", optimizer)

                    optimizer.zero_grad()

                else:
                    # gradient accumulation -> no optimizer step
                    self.training_step(model=model, batch=batch, batch_idx=batch_idx)

                #self.fabric.call("on_train_batch_end", self._current_train_return, batch, batch_idx)

                # this guard ensures, we only step the scheduler once per global step
                if should_optim_step:
                    if scheduler is not None:
                        scheduler.step()

                # add output values to progress bar
                if self.global_step%5==0:
                    self._format_iterable(iterable, self._current_train_return)


                # only increase global step if optimizer stepped
                self.global_step += int(should_optim_step)

                if self.should_validate_in_train_loop:
                    self.val_loop({"model": model,
                                    "optim": optimizer,
                                    "scheduler": scheduler}, val_loader)

                # stopping criterion on step level
                if self.max_steps is not None and self.global_step >= self.max_steps:
                    self.should_stop = True
                    break

            avg_tgt_input_ids = total_tgt_input_ids / (batch_idx+1)
            self._log({"avg_tgt_input_ids": avg_tgt_input_ids, "global_step": self.global_step}, step=self.global_step)

            #? iterable end
            train_loader = self.reload_dataloader(train_loader)

        #self.fabric.call("on_train_epoch_end")


    def reload_dataloader(self, dataloader, stage="TRAIN"):
        if dataloader.dataset.chunk_count > 1:
            dataloader.dataset.next_chunk()
            # Evaluation stages use the same safe worker setup as main.py
            # (avoids the fork+CUDA/NCCL deadlock).
            if stage == "TRAIN":
                num_workers = self.cfg.data.dataloader_num_workers
                extra = {}
            else:
                num_workers = getattr(self.cfg.data, "eval_dataloader_num_workers", 0)
                extra = {"persistent_workers": True, "multiprocessing_context": "spawn"} if num_workers > 0 else {}
            dataloader = DataLoader(
                dataloader.dataset,
                batch_size=dataloader.batch_size,
                shuffle=stage=="TRAIN",
                collate_fn=dataloader.collate_fn,
                num_workers=num_workers,
                **extra,
            )
            dataloader = self.fabric.setup_dataloaders(
                dataloader,
                use_distributed_sampler=self.use_distributed_sampler
            )
        return dataloader


    def _run_eval_loop(self, model, loader, desc, stage, limit_batches=float("inf")):
        """Runs the whole loader chunk by chunk through inference -> postprocess -> evaluation, then syncs across devices.

        Shared by val_loop/test. After the call, self.evaluation holds the
        (all-device-summed) confusion matrix. The model is switched to eval mode;
        the caller is responsible for switching back to train mode.
        """
        model.eval()
        torch.set_grad_enabled(False)
        self.evaluation.reset()
        for i in range(loader.dataset.chunk_count):
            iterable = self.progbar_wrapper(loader, total=len(loader), desc=f"{desc}.{str(i).zfill(2)}")
            for batch_idx, batch in enumerate(iterable):
                if self.should_stop or batch_idx >= limit_batches:
                    break
                output = model.inference(batch)
                results = self.postprocessor(batch, output)
                self.evaluation.update(results["pred_labels"], batch["multi_hot_labels"])
            loader = self.reload_dataloader(loader, stage=stage)
        # sync confusion matrix over all devices
        self.evaluation.set_data(self.fabric.all_reduce(self.evaluation.get_data(), reduce_op="sum"))

    def val_loop(
        self,
        state: Mapping,
        val_loader: Optional[torch.utils.data.DataLoader],
        limit_batches: Union[int, float] = float("inf"),
    ) -> None:
        """Validation loop: collects predictions via inference, computes metrics, and saves the best checkpoint per monitor."""
        # no validation if val_loader wasn"t passed
        if val_loader is None:
            return

        model = state['model']
        self._run_eval_loop(model, val_loader, "Val", "VAL", limit_batches)

        if self.fabric.is_global_zero:
            result = self.evaluation.compute()
            result = apply_to_collection(result, torch.Tensor, lambda x: x.detach())
            result = {f"val_{k}":v.cpu().item() for k,v in result.items()}
            self.fabric.print(result)
            result['epoch'] = self.current_epoch
            result['global_step'] = self.global_step
            self._val_metric_returns.append(result)
            self._log(result, step=self.global_step)

        self.evaluation.reset()

        # self.fabric.call("on_validation_epoch_end")

        # self.fabric.call("on_validation_model_train")    # calls `model.train()`
        model.train()
        torch.set_grad_enabled(True)

        if self.fabric.is_global_zero:
            for monitor in self._train_monitor_logs.keys():
                new_log = self._train_monitor_logs[monitor][-1].copy()
                new_log["epoch"] = self.current_epoch
                new_log["steps"] = self.global_step
                new_log["value"] = self._val_metric_returns[-1][monitor]
                self._train_monitor_logs[monitor].append(new_log)
                valid_prefix = f"Ep{self.current_epoch}/step{self.global_step}"

                best_value = self.compare_values(
                    new_log["value"],
                    self._train_monitor_best[monitor]["value"],
                    new_log["mode"]
                )
                if best_value != self._train_monitor_best[monitor]["value"]:
                    self._train_monitor_best[monitor]["value"] = best_value
                    msg = f"{valid_prefix} Best {monitor} : {best_value}"
                    self.fabric.print(msg)
                    # Broadcast the decision to save to all ranks
                    should_save = torch.tensor(1, device=self.fabric.device)
                else:
                    msg = f"{valid_prefix} {monitor} : {new_log['value']}"
                    self.fabric.print(msg)
                    should_save = torch.tensor(0, device=self.fabric.device)

                # Broadcast save decision to all ranks
                should_save = self.fabric.broadcast(should_save, src=0)

                # Broadcast best_value to all ranks for consistent filename
                best_value_tensor = torch.tensor(best_value, device=self.fabric.device, dtype=torch.float32)
                best_value_tensor = self.fabric.broadcast(best_value_tensor, src=0)

                # All ranks participate in save with the same value
                if should_save.item() == 1:
                    self.save(state, monitor, best_value_tensor.item())
        else:
            # Non-zero ranks wait for save decisions
            for monitor in self._train_monitor_logs.keys():
                should_save = torch.tensor(0, device=self.fabric.device)
                should_save = self.fabric.broadcast(should_save, src=0)

                # Receive best_value from rank 0
                best_value_tensor = torch.tensor(0.0, device=self.fabric.device, dtype=torch.float32)
                best_value_tensor = self.fabric.broadcast(best_value_tensor, src=0)

                if should_save.item() == 1:
                    self.save(state, monitor, best_value_tensor.item())


    def compare_values(self, current_value, best_value, operation="max"):
        if operation == "max":
            if current_value > best_value:
                return current_value
        elif operation == "min":
            if current_value < best_value:
                return current_value
        return best_value


    def training_step(self, model: torch.nn.Module, batch: Any, batch_idx: int) -> torch.Tensor:
        """A single training step: forward -> loss -> backward. The optimizer step is performed by the caller."""
        output: Union[torch.Tensor, Mapping[str, Any]] = model(batch)
        results = self.postprocessor(batch, output)
        results.update(self.criterion(output, batch))  #*default {"loss" : Torch.tensor(value)}
        loss = results["loss"]

        scaled_loss = loss / self.grad_accum_steps if self.grad_accum_steps > 1 else loss

        # self.fabric.call("on_before_backward", loss)
        self.fabric.backward(scaled_loss)
        # self.fabric.call("on_after_backward")

        loss = loss.detach()

        # all_reduce is a distributed collective, so only perform it on steps that
        # actually log.
        if self.global_step % 50 == 0:
            reduced_loss = self.fabric.all_reduce(loss, reduce_op="mean")
            log_data = {
                "train_loss" : reduced_loss.item(),
                "epoch" : self.current_epoch,
                "global_step" : self.global_step
            }
            self._log(log_data, step=self.global_step)

        # avoid gradients in stored/accumulated values -> prevents potential OOM
        # (progress-bar display only — the local loss is sufficient)
        self._current_train_return = loss

        return loss


    @property
    def should_validate_after_epoch(self) -> bool:
        """Whether to validate this epoch when validation_frequency is an int (per-epoch)."""
        if isinstance(self.validation_frequency, int):
            should_validate = self.current_epoch % self.validation_frequency == 0
            if should_validate:
                return self.should_skip_validate
        return False


    @property
    def should_validate_in_train_loop(self) -> bool:
        """Whether to validate at this step when validation_frequency is a float (step fraction)."""
        if isinstance(self.validation_frequency, float):
            if not hasattr(self, "val_freq_steps"):
                self.val_freq_steps = int(self.num_training_steps*self.validation_frequency)
            should_validate = self.global_step % self.val_freq_steps == 0
            if should_validate:
                return self.should_skip_validate
        return False


    @property
    def should_skip_validate(self) -> bool:
        if self.log_skip > self.val_count:
            self.val_count+=1
            return False
        else:
            return True


    def progbar_wrapper(self, iterable: Iterable, total: int, **kwargs: Any):
        """Wraps the iterable with a tqdm progress bar on global rank 0 only."""
        if self.fabric.is_global_zero:
            return tqdm(iterable, total=total, **kwargs)
        return iterable


    def load(self, state: Optional[Mapping], path: str, with_logger: bool=True) -> None:
        """Loads a checkpoint file and restores the state (model/steps/monitor logs, ...)."""
        if state is None:
            raise RuntimeError(f"State is not served")

        # The model is loaded strictly (key mismatches raise immediately);
        # optim/scheduler are loaded leniently and fall back to fresh state.
        aux_state = {k: v for k, v in state.items() if k != "model"}
        if "model" in state:
            remainder = self.fabric.load(path, {"model": state["model"]}, strict=True)
        else:
            remainder = self.fabric.load(path, {}, strict=False)
        if aux_state:
            try:
                self.fabric.load(path, aux_state, strict=False)
            except Exception as e:
                self.fabric.print(
                    f"Optimizer/scheduler state not restored from checkpoint ({e}); continuing with fresh state."
                )
        self.global_step = remainder.pop("global_step")
        self.current_epoch = remainder.pop("current_epoch")
        self._train_monitor_logs=remainder.pop("_train_monitor_logs")
        self._train_monitor_best=remainder.pop("_train_monitor_best")
        self._val_metric_returns=remainder.pop("_val_metric_returns")
        self.seed=remainder.pop("seed")
        self.val_count=remainder.pop("val_count")
        if with_logger and "logger_id" in remainder:
            wandb.finish()
            loggers = WandbLogger(**self.cfg.logger,
                                  group=self.cfg.data.dataset,
                                  id=remainder.pop("logger_id"))
            loggers.experiment.define_metric("global_step")
            loggers.experiment.define_metric("*", step_metric="global_step")
            self.fabric._loggers = [loggers]
        msg = f"Load model from {path}"
        self.fabric.print(msg)
        msg = f"Unused Checkpoint Values: {remainder.keys()}"
        self.fabric.print(msg)


    def save(self, state: Optional[Mapping], monitor:str = "", value:float=0.0) -> None:
        """Saves the current state into checkpoint_dir and deletes the previous best checkpoint."""
        whole_part, decimal_part = f"{value*100:.2f}".split(".")

        prefix = f"{monitor}-{whole_part.zfill(2)}.{decimal_part}"
        if state is None:
            state = {}

        # Real loggers (e.g., wandb) provide an experiment id; the dummy logger
        # (logger=default -> [0]) falls back to the seed.
        logger_obj = self.fabric.logger
        if hasattr(logger_obj, "experiment") and hasattr(logger_obj.experiment, "id"):
            logger_id = logger_obj.experiment.id
        else:
            logger_id = str(self.seed)

        ckpt_name = f"{prefix}-ep-{self.current_epoch:03d}-steps-{self.global_step}.ckpt"

        path = Path(self.checkpoint_dir)

        if self.fabric.is_global_zero:
            path.mkdir(parents=True, exist_ok=True)
        path = path/ckpt_name

        # Update the tracker path before serialization so the checkpoint's own
        # best-path entry points to itself; the previous best is deleted afterwards.
        best_before_path = self._train_monitor_best[monitor]["path"]
        self._train_monitor_best[monitor]["path"] = path

        state.update(
            global_step=self.global_step,
            current_epoch=self.current_epoch,
            _train_monitor_logs=self._train_monitor_logs,
            _train_monitor_best=self._train_monitor_best,
            _val_metric_returns=self._val_metric_returns,
            seed=self.seed,
            logger_id=logger_id,
            val_count=self.val_count
        )

        # fabric.save() must be called on all ranks for DDP synchronization.
        # optim/scheduler must be saved as well so that optimizer moments and the LR
        # schedule are restored on resume.
        self.fabric.save(path, dict(state))

        if self.fabric.is_global_zero:
            msg = f"Save {self.cfg.logger.name} to {ckpt_name}"
            self.fabric.print(msg)
            # Delete only the previous best after the new file is fully written
            # (protecting the current file).
            if best_before_path and Path(best_before_path) != path:
                self.fabric._strategy.checkpoint_io.remove_checkpoint(best_before_path)


    @staticmethod
    def _format_iterable(
        prog_bar,
        candidates: Optional[Union[torch.Tensor, Mapping[str, Union[torch.Tensor, float, int]]]],
        prefix: str=""
    ):
        """Displays values such as the loss as the progress-bar postfix."""
        if isinstance(prog_bar, tqdm) and candidates is not None:
            postfix_str = ""
            float_candidates = apply_to_collection(candidates, torch.Tensor, lambda x: x.item())
            if isinstance(candidates, torch.Tensor):
                postfix_str += f" {prefix}_loss: {float_candidates:.3f}"
            elif isinstance(candidates, Mapping):
                for k, v in float_candidates.items():
                    postfix_str += f" {prefix}_{k}: {v:.3f}"

            if postfix_str:
                prog_bar.set_postfix_str(postfix_str)


    def test(
        self,
        model: torch.nn.Module,
        test_loader: torch.utils.data.DataLoader,
        ckpt_path: Optional[str] = None,
        with_logger: bool = True,
        monitor: str = "val_micro_f1",
        save_confmat: bool = True
    ) -> None:
        """Test entry point: loads the best (or specified) checkpoint and computes test-set metrics."""
        if test_loader is None:
            return

        #self.fabric.launch()

        # setup dataloaders
        test_loader = self.fabric.setup_dataloaders(
            test_loader,
            use_distributed_sampler=self.use_distributed_sampler
        )

        model = self.fabric.setup(model)
        if hasattr(model, "mark_forward_method"):
            model.mark_forward_method("inference")

        # load best checkpoint if not explicitly provided
        if ckpt_path is None:
            # Decide the path on rank 0, then broadcast to all ranks.
            if self.fabric.is_global_zero:
                ckpt_path_str = str(self._train_monitor_best[monitor]['path'])
                # If the tracked path is empty (nothing saved yet) or the file is gone
                # (top-1 rotation / external deletion), recover by searching
                # checkpoint_dir for the best checkpoint (same rule as main.py).
                if not ckpt_path_str or not Path(ckpt_path_str).exists():
                    ckpt_dir = Path(self.checkpoint_dir)
                    cands = [p for p in ckpt_dir.glob("*.ckpt") if not p.name.startswith("last")]
                    if not cands:
                        cands = list(ckpt_dir.glob("*.ckpt"))
                    # Filenames are "{monitor}-{value:zfill}-ep-..." -> the last in
                    # lexicographic order has the best score.
                    ckpt_path_str = str(sorted(cands)[-1]) if cands else ""
            else:
                ckpt_path_str = ""
            # Broadcast the path string to all ranks
            ckpt_path = self.fabric.broadcast(ckpt_path_str, src=0)
            if not ckpt_path:
                raise FileNotFoundError(
                    f"No checkpoint to test in {self.checkpoint_dir} "
                    f"(tracker empty and no *.ckpt found)."
                )

        self.load({"model": model}, ckpt_path, with_logger)

        self.set_seed()
        test_result = dict()

        self._run_eval_loop(model, test_loader, "TEST", "TEST")

        if self.fabric.is_global_zero:
            result = self.evaluation.compute()
            if isinstance(ckpt_path, str):
                ckpt_path_path = Path(ckpt_path)
                if save_confmat:
                    torch.save(self.evaluation._confmat.confmat.cpu(), ckpt_path_path.parent/'confmat.pt')
            else:
                if save_confmat:
                    torch.save(self.evaluation._confmat.confmat.cpu(), ckpt_path.parent/'confmat.pt')
            result = apply_to_collection(result, torch.Tensor, lambda x: x.detach())
            result = {f"test_{k}":v for k,v in result.items()}
            self._log(result)
            test_result.update(result)
        self.evaluation.reset()
        model.train()
        torch.set_grad_enabled(True)
        return test_result


