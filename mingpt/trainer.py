"""
Simple training loop; Boilerplate that could apply to any arbitrary neural network,
so nothing in this file really has anything to do with GPT specifically.
"""

from collections import defaultdict
from datetime import datetime
import pathlib
import time

import torch
from torch.utils.data.dataloader import DataLoader

from mingpt.utils import CfgNode as CN


class StopTraining(Exception):
    """Signal that a training loop should stop after early stopping."""

    pass


def early_stopping_callback(
    trainer, save_path: str = f"losses/{datetime.now():%Y-%m-%d %H:%M:%S%z}.txt"
):
    """Save the best validation checkpoint and stop after patience is exhausted."""
    if not hasattr(trainer, "val_loss"):
        raise AttributeError("Trainer needs a validation set to do early stopping.")
    if not hasattr(trainer, "best_val_loss"):
        trainer.best_val_loss = float("inf")
    path = pathlib.Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with open(path, "w") as f:
            pass
    min_delta = trainer.min_delta
    patience = trainer.patience
    losses = trainer.val_loss
    current_loss = losses[-1]

    if current_loss >= (trainer.best_val_loss - min_delta):
        trainer.wait += 1
    else:
        trainer.wait = 0

    # Check if this is the best validation loss so far
    if current_loss < trainer.best_val_loss:
        trainer.best_val_loss = current_loss
        # Save the best checkpoint
        best_ckpt_path = pathlib.Path(trainer.ckpt_path) / "best.pt"
        torch.save(trainer.model.state_dict(), best_ckpt_path)
        print(
            f"✨ New best model saved! (val_loss: {current_loss:.6f}) -> {best_ckpt_path}"
        )
    if trainer.wait >= patience:
        # if we reach here, it means that we should stop
        print(
            f"Training is stopping because val_loss has not improved of at least {min_delta} for {patience} epochs."
        )
        best_loss = min(losses)
        argmin = losses.index(best_loss)
        with open(path, "w") as f:
            f.write(str(losses))
            f.write(f"Best loss at epoch {argmin}: {best_loss}")
        raise StopTraining
    else:
        return


def validation_callback(trainer):
    """Run one validation pass and append its average loss to the trainer."""
    print("Running validation loop!")
    total_loss = 0
    model, config = trainer.model, trainer.config
    model.eval()
    val_loader = DataLoader(
        trainer.val_dataset,
        shuffle=False,
        pin_memory=True,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )
    data_iter = iter(val_loader)
    num_batches = len(data_iter)
    with_conditioning = trainer.with_conditioning
    with torch.no_grad():
        while True:
            try:
                batch = next(data_iter)
            except StopIteration:
                # Print loss result of validation loop and add it to the trainer
                avg_loss = total_loss / num_batches
                print(f"Validation loop performed with an average loss of {avg_loss}.")
                if not hasattr(trainer, "val_loss"):
                    trainer.val_loss = []
                trainer.val_loss.append(total_loss / num_batches)
                model.train()
                return
            batch = [t.to(trainer.device) for t in batch]
            if with_conditioning and trainer.with_diagrams:
                x, y, cond, diag = batch
                # forward the model
                _, loss = model(x, y, cond, diag)
            elif with_conditioning:
                x, y, cond = batch
                _, loss = model(x, y, cond)
            else:
                if len(batch) == 3:
                    x, y, _ = batch
                else:
                    x, y = batch
                _, loss = model(x, y)
            # forward the model
            total_loss += loss.item()


def checkpoint_callback(trainer):
    """Save the current model state using the trainer epoch and checkpoint name."""
    path = pathlib.Path(trainer.ckpt_path)
    name = trainer.ckpt_name
    ckpt_name = f"e-{trainer.epoch_num}{name}.pt"
    ckpt_path = path / ckpt_name
    torch.save(trainer.model.state_dict(), ckpt_path)
    print(f"New checkpoint saved: {ckpt_path}")
    return


class Trainer:
    """Minimal callback-driven training loop for the repository's models."""

    @staticmethod
    def get_default_config():
        """Return default device, dataloader, optimizer, and iteration settings."""
        C = CN()
        # device to train on
        C.device = "auto"
        # dataloder parameters
        C.num_workers = 4
        # optimizer parameters
        C.max_iters = None
        C.batch_size = 64
        C.learning_rate = 3e-4
        C.betas = (0.9, 0.95)
        C.weight_decay = 0.1  # only applied on matmul weights
        C.grad_norm_clip = 1.0
        return C

    def __init__(
        self,
        config,
        model,
        train_dataset,
        val_dataset=None,
        with_conditioning: bool = False,
        with_diagrams: bool = False,
    ):
        """Initialize a trainer and move the model to the configured device."""
        self.config = config
        self.model = model
        self.optimizer = None
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.callbacks = defaultdict(list)
        self.with_conditioning = with_conditioning
        self.with_diagrams = with_diagrams

        # determine the device we'll train on
        if config.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = config.device
        self.model = self.model.to(self.device)
        print("running on device", self.device)

        # variables that will be assigned to trainer class later for logging and etc
        self.iter_num = 0
        self.epoch_num = 0
        self.iter_time = 0.0
        self.iter_dt = 0.0

        # for early stopping
        self.wait = 0

    def add_callback(self, onevent: str, callback):
        """Register a callback without replacing existing callbacks for an event."""
        self.callbacks[onevent].append(callback)

    def set_callback(self, onevent: str, callback):
        """Replace all callbacks registered for an event."""
        self.callbacks[onevent] = [callback]

    def trigger_callbacks(self, onevent: str):
        """Invoke callbacks registered for an event in registration order."""
        for callback in self.callbacks.get(onevent, []):
            callback(self)

    def run(self):
        """Train until the configured maximum iteration count is reached."""
        model, config = self.model, self.config

        # setup the optimizer
        self.optimizer = model.configure_optimizers(config)

        # setup the dataloader
        train_loader = DataLoader(
            self.train_dataset,
            shuffle=True,
            pin_memory=True,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
        )

        model.train()
        self.iter_time = time.time()
        data_iter = iter(train_loader)
        self.trigger_callbacks("on_epoch_end")
        while True:
            # fetch the next batch (x, y) and re-init iterator if needed
            try:
                batch = next(data_iter)
            except StopIteration:
                print(f"End of epoch {self.epoch_num}.")
                self.trigger_callbacks("on_epoch_end")
                data_iter = iter(train_loader)
                self.epoch_num += 1
                batch = next(data_iter)
            batch = [t.to(self.device) for t in batch]
            if self.with_conditioning and self.with_diagrams:
                x, y, cond, diag = batch
                # forward the model
                logits, self.loss = model(x, y, cond, diag)
            elif self.with_conditioning:
                x, y, cond = batch
                # forward the model
                logits, self.loss = model(x, y, cond)
            else:
                if len(batch) == 3:
                    # happens during finetuning because the diagrams are always returned
                    x, y, _ = batch
                else:
                    x, y = batch
                logits, self.loss = model(x, y)

            # backprop and update the parameters
            model.zero_grad(set_to_none=True)
            self.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)
            self.optimizer.step()

            self.trigger_callbacks("on_batch_end")
            self.iter_num += 1
            tnow = time.time()
            self.iter_dt = tnow - self.iter_time
            self.iter_time = tnow

            # termination conditions
            if config.max_iters is not None and self.iter_num >= config.max_iters:
                break
