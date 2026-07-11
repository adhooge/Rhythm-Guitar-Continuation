import json
import pathlib
import sys

from argparse import ArgumentParser
from mingpt.deep_learning_model import PreAttentionDiagramModel
import torch

from mingpt.dataset import PreTrainDataset
from mingpt.model import GPT
from mingpt.trainer import (
    Trainer,
    checkpoint_callback,
    early_stopping_callback,
    validation_callback,
    StopTraining,
)
from mingpt.utils import set_seed

stdout = sys.stdout


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-t", "--token2number", type=str, required=True)
    parser.add_argument("-l", "--log", type=str, default="pretrain.log")
    parser.add_argument("-s", "--source", type=str, required=True)
    parser.add_argument("--model", type=str, default="gpt-nano")
    parser.add_argument("-d", "--dest", type=str, required=True)
    parser.add_argument("--preattention", action="store_true")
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
    parser.add_argument("-b", "--batchsize", type=int, default=256)
    parser.add_argument(
        "-f",
        "--force-retrain",
        action="store_true",
        help="By default, the script will load the latest checkpoint if any. This flag turns off that behavior.",
    )
    parser.add_argument("-n", "--name-ckpt", type=str, default="test_pretrain")
    args = parser.parse_args()
    ckpt_path = pathlib.Path(f"ckpt_pretraining/{args.dest}")
    ckpt_path.mkdir(parents=True, exist_ok=True)
    path2splits = pathlib.Path(args.source)

    logfile = open(args.log, "a")
    sys.stdout = stdout
    set_seed(3407)
    print("Loading tokens dictionaries...")
    with open(args.token2number, "r") as f:
        token2number = json.load(f)
    number2token = {v: k for k, v in token2number.items()}
    print("Processing all splits...")
    for s in range(1):
        print("%" * 20)
        print("%" * 20)
        split = s
        print(f"Processing split {split}")
        print("Loading data")
        with open(path2splits / f"train{split}.json", "r", encoding="utf-8") as f:
            train_data = json.load(f)
        with open(path2splits / f"test{split}.json", "r", encoding="utf-8") as f:
            val_data = json.load(f)
        train_dataset = PreTrainDataset(
            train_data,
            "train",
            token2number=token2number,
            length=1024,
            with_modulo2=not args.disable_mod2,
            with_modulo4=not args.disable_mod4,
            with_texture=not args.disable_texture,
        )
        val_dataset = PreTrainDataset(
            val_data,
            "val",
            token2number=token2number,
            length=1024,
            with_modulo2=not args.disable_mod2,
            with_modulo4=not args.disable_mod4,
            with_texture=not args.disable_texture,
        )
        print("Done!")
        print("#" * 20)
        print("Preparing model and trainer...")
        model_config = GPT.get_default_config()
        model_config.model_type = args.model
        model_config.vocab_size = train_dataset.get_vocab_size()
        model_config.block_size = train_dataset.get_block_size()
        model_config.padding_value = token2number["<PAD>"]
        if args.preattention:
            model = PreAttentionDiagramModel(
                config=model_config,
                conditioning_size=2 + 4 + 6,
                cond_embedding_size=48,
                diagram_cond_size=8 * 4 * (6 + 1),
                diagram_embed_size=48,
            )
        else:
            model = GPT(model_config)
        if any(ckpt_path.iterdir()) and not args.force_retrain:
            # There are some checkpoints, load the latest
            files = list(ckpt_path.glob(f"e-*-split_{split}.pt"))
            if len(files) == 0:
                print("No checkpoint found, skipping...")
                break
            epochs = [
                int(file.name.split("-")[1].replace(args.name_ckpt, ""))
                for file in files
            ]
            highest_epoch = max(epochs)
            path = ckpt_path / (
                f"e-{highest_epoch}" + args.name_ckpt + f"-split_{split}.pt"
            )
            weights = torch.load(
                path,
                weights_only=False,  # should stay false
                map_location=torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu"),
            )
            model.load_state_dict(weights)
            print(f"Loaded epoch {highest_epoch}.")
        else:
            highest_epoch = None
        print(model)
        train_config = Trainer.get_default_config()
        train_config.batch_size = args.batchsize
        train_config.learning_rate = (
            5e-4  # the model we're using is so small that we can go a bit faster
        )
        train_config.max_iters = 1e20
        train_config.num_workers = 0
        trainer = Trainer(
            train_config,
            model,
            train_dataset,
            val_dataset,
            with_conditioning=args.preattention,
        )
        trainer.epoch_num = highest_epoch if highest_epoch is not None else 0
        print("Ready! Let's start training!")
        print("#" * 20)

        def batch_end_callback(trainer):
            """Print periodic training progress for the active trainer."""
            if trainer.iter_num % 100 == 0:
                print(
                    f"iter_dt {trainer.iter_dt * 1000:.2f}ms; iter {trainer.iter_num}: train loss {trainer.loss.item():.5f}"
                )

        trainer.set_callback("on_batch_end", batch_end_callback)

        trainer.add_callback("on_epoch_end", validation_callback)
        trainer.min_delta = 0.0
        trainer.patience = 3
        trainer.add_callback("on_epoch_end", early_stopping_callback)
        trainer.ckpt_path = ckpt_path
        trainer.ckpt_path.mkdir(parents=True, exist_ok=True)
        trainer.ckpt_name = args.name_ckpt + f"-split_{split}"
        trainer.add_callback("on_epoch_end", checkpoint_callback)

        try:
            trainer.run()
        except StopTraining:
            print("Early stopping was triggered, moving to next split.")

    sys.stdout = stdout
    logfile.close()
