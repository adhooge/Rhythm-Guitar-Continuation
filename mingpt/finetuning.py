import copy
import json
import pathlib
import sys
import numpy as np

import torch

from mingpt.dataset import FineTuneDataset
from mingpt.deep_learning_model import PreAttentionDiagramModel
from mingpt.model import GPT
from mingpt.trainer import (
    Trainer,
    checkpoint_callback,
    early_stopping_callback,
    validation_callback,
    StopTraining,
)
from mingpt.utils import set_seed
from argparse import ArgumentParser

stdout = sys.stdout


def _custom_loading(old_sd, new_sd):
    """Copy matching or overlapping tensors from an old state dict into a new one."""
    for name, old_param in old_sd.items():
        if name in new_sd:
            new_param = new_sd[name]
            if old_param.shape == new_param.shape:
                new_param.copy_(old_param)  # Exact match
            elif len(old_param.shape) == len(new_param.shape):  # Resized layer
                min_dims = tuple(
                    min(old_dim, new_dim)
                    for old_dim, new_dim in zip(old_param.shape, new_param.shape)
                )
                slices = tuple(slice(0, min_dim) for min_dim in min_dims)
                new_param[slices].copy_(old_param[slices])  # Copy overlapping portion
    return new_sd


def adjust_precision(token, precision):
    """Round the numeric part of a token while preserving integer tokens."""
    if not ":" in token:
        return token
    label, value = token.split(":")

    if str(int(float(value))) == value:
        return token
    rounded_value = np.float64(value)

    new_token = f"{label}:{rounded_value}"

    return new_token


def _print(txt):
    """Print immediately so progress is visible in redirected training logs."""
    print(txt, flush=True)


def main(args) -> int:
    """Load split data, finetune a checkpoint, and save model artifacts."""
    if args.logfile is not None:
        logfile = open(args.logfile, "a")
        sys.stdout = logfile
    set_seed(args.seed)
    _print("Loading tokens dictionaries...")
    tok2numfile = pathlib.Path(args.tokens)
    with open(tok2numfile, "r") as f:
        token2number = json.load(f)
    number2token = {v: k for k, v in token2number.items()}
    dest_path = pathlib.Path(args.dest)
    dest_path.mkdir(parents=True, exist_ok=True)
    _print("Processing all splits...")
    for s in range(1):
        _print("%" * 20)
        _print("%" * 20)
        split = s
        _print(f"Processing split {split}")
        _print("Loading data")
        split_path = pathlib.Path(args.split)
        with open(split_path / "train.json", "r", encoding="utf-8") as f:
            train_data = json.load(f)
        with open(split_path / "val.json", "r", encoding="utf-8") as f:
            val_data = json.load(f)
        with open(split_path / "test.json", "r", encoding="utf-8") as f:
            test_data = json.load(f)
        train_dataset = FineTuneDataset(
            train_data,
            "train",
            token2number=copy.deepcopy(token2number),
            length=1024,
            with_modulo2=not args.disable_mod2,
            with_modulo4=not args.disable_mod4,
            with_texture=not args.disable_texture,
        )
        val_dataset = FineTuneDataset(
            val_data,
            "val",
            token2number=train_dataset.token2number,
            length=1024,
            with_modulo2=not args.disable_mod2,
            with_modulo4=not args.disable_mod4,
            with_texture=not args.disable_texture,
        )
        _print("Done!")
        _print("#" * 20)
        _print("Preparing model and trainer...")
        model_config = GPT.get_default_config()
        model_config.model_type = "gpt-nano"
        model_config.vocab_size = len(token2number)
        model_config.block_size = train_dataset.get_block_size()
        model_config.padding_value = token2number["<PAD>"]
        if args.disable_dropout:
            model_config.resid_pdrop = 0.0
            model_config.attn_pdrop = 0.0
        if args.preattention:
            model = PreAttentionDiagramModel(
                config=model_config,
                conditioning_size=2 + 4 + 6,
                cond_embedding_size=48,
                diagram_cond_size=8 * 4 * (6 + 1),
                diagram_embed_size=48,
                additional_loss=args.diagloss > 0.0,
                add_loss_weight=args.diagloss,
            )
        else:
            model = GPT(model_config)
        # Load pretrained model
        try:
            model.load_state_dict(
                torch.load(
                    args.ckpt,
                    map_location=torch.device("cuda")
                    if torch.cuda.is_available()
                    else torch.device("cpu"),
                ),
                strict=False,
            )
        except RuntimeError:
            old_sd = torch.load(
                f"{args.ckpt}split{split}.pt",
                map_location=torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu"),
            )
            new_sd = model.state_dict()
            fixed_sd = _custom_loading(old_sd, new_sd)
            model.load_state_dict(fixed_sd)
        _print(model)
        train_config = Trainer.get_default_config()
        train_config.learning_rate = 5e-5  # go slow for finetuning
        train_config.max_iters = 1e20
        train_config.num_workers = 0
        trainer = Trainer(
            train_config,
            model,
            train_dataset,
            val_dataset,
            with_conditioning=args.preattention,
        )
        _print("Ready! Let's start training!")
        _print("#" * 20)

        def batch_end_callback(trainer):
            """Print periodic training progress for the active trainer."""
            if trainer.iter_num % 100 == 0:
                _print(
                    f"iter_dt {trainer.iter_dt * 1000:.2f}ms; iter {trainer.iter_num}: train loss {trainer.loss.item():.5f}"
                )

        trainer.set_callback("on_batch_end", batch_end_callback)

        trainer.add_callback("on_epoch_end", validation_callback)
        trainer.min_delta = 0.0
        trainer.patience = args.patience
        trainer.add_callback("on_epoch_end", early_stopping_callback)
        trainer.ckpt_path = dest_path
        trainer.ckpt_name = f"{args.name}-split_{split}"
        trainer.add_callback("on_epoch_end", checkpoint_callback)
        trainer.with_conditioning = args.preattention
        trainer.with_diagrams = args.preattention
        with open(dest_path / "train_config.json", "w") as f:
            json.dump(train_config.__dict__, f, indent="\t")
        with open(dest_path / "model_config.json", "w") as f:
            json.dump(model_config.__dict__, f, indent="\t")
        try:
            trainer.run()
        except StopTraining:
            _print("Early stopping was triggered, moving to next split.")

    sys.stdout = stdout
    if args.logfile is not None:
        logfile.close()
    return 0


if __name__ == "__main__":
    parser = ArgumentParser(description="Script to finetune a pretrained model.")
    parser.add_argument(
        "-l",
        "--logfile",
        type=str,
        required=False,
        help="Path to log script advancement.",
    )
    parser.add_argument(
        "-L",
        "--diagloss",
        type=float,
        default=0.0,
        help="Weight for additional diag loss. Is disabled by default. Recommended value is 0.01.",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=3407,
        help="Random seed to initialize everything.",
    )
    parser.add_argument(
        "-t",
        "--tokens",
        type=str,
        required=True,
        help="Path to token2number.json file",
    )
    parser.add_argument(
        "-S", "--split", type=str, required=True, help="Path to split files"
    )
    parser.add_argument(
        "-c",
        "--ckpt",
        type=str,
        required=True,
        help="Path to checkpoint of pretrained model.",
    )
    parser.add_argument(
        "-P",
        "--preattention",
        action="store_true",
        help="Flag to load a model with preattention.",
    )
    parser.add_argument(
        "--disable-texture",
        action="store_true",
        help="Flag to turn off texture conditioning in the preattention. Sets all texture values to zero without changing the size of the model.",
    )
    parser.add_argument(
        "--disable-mod2",
        action="store_true",
        help="Flag to turn off mod2 measure number structure conditioning in the preattention. Sets the values to zero without changing the size of the model.",
    )
    parser.add_argument(
        "--disable-mod4",
        action="store_true",
        help="Flag to turn off mod4 measure number structure conditioning in the preattention. Sets the values to zero without changing the size of the model.",
    )
    parser.add_argument(
        "-p",
        "--patience",
        type=int,
        default=20,
        help="Number of epochs before EarlyStopping. Default is 20.",
    )
    parser.add_argument(
        "-d", "--dest", type=str, default="ckpt", help="Path to save checkpoints."
    )
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        default="finetuning",
        help="Prefix for the checkpoints filenames.",
    )
    parser.add_argument(
        "--disable-dropout",
        action="store_true",
        help="Disable drop out in all layers except embeddings",
    )
    args = parser.parse_args()
    sys.exit(main(args))
