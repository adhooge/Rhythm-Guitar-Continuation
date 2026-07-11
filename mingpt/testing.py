import json
import pathlib
import random
import sys
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
import torch

import config as C
import mingpt.metrics as M
from mingpt.rulebased import SmartCopier
from mingpt.dataset import TestingDataset
from mingpt.deep_learning_model import (
    PreAttentionDiagramModel,
)
from mingpt.model import GPT
from pyguitarpro import generate_gp5_from_tokens

TICKS_PER_QUARTERNOTE = C.TICKS


def _average_metrics(metrics):
    """Compute per-metric means and totals for grammar mistakes."""
    val_lists = defaultdict(list)
    for _, v in metrics.items():
        for k, v in v.items():
            val_lists[k].append(v)
    out = {k: mean(v) for k, v in val_lists.items()}
    out["grammar_mistakes"] *= len(val_lists["grammar_mistakes"])
    return out


def _stdev_metrics(metrics):
    """Compute per-metric standard deviations and grammar-mistake totals."""
    val_lists = defaultdict(list)
    for _, v in metrics.items():
        for k, v in v.items():
            val_lists[k].append(v)
    out = {k: stdev(v) for k, v in val_lists.items()}
    out["grammar_mistakes"] *= len(val_lists["grammar_mistakes"])
    return out


def _add_metrics(
    gen,
    legible_gen,
    gt,
    x,
    data_point,
    metrics,
    end_prompt,
    diagrams_per_onset,
    token2number,
    texture_distance,
):
    """add_metrics
    Add metrics values on new generation to the global results dict.

    Parameters
    ----------
    gen : List[int]
        Generated tokens, as a list of int.
    legible_gen : List[str]
        Generated tokens, in their str format.
    gt : List[str]
        Ground-truth tokens in str format, to use as reference for the metrics.
    x : List[int]
        Ground-truth tokens in int format, to use as reference for the metrics.
    data_point : Dict
        Dict from the dataset representing the data point. Must have the 'file' and 'patternStart' keys.
    metrics : Dict[str, Dict[str, float]]
        Dict of the previously computed metrics values.
    end_prompt : int
        index of the token marking the end of the prompt
    diagrams_per_onset : Dict[float, str]
        Dict of the diagrams in text format, organized per onsets
    token2number : Dict[str, int]
        Mapping between a token string and its int value
    texture_distance : List[float]
        List of expected texture distance values, 3 for the horizontal distance, 3 for the vertical.

    Returns
    -------
    Dict[str, Dict[str, float]]
        Updated `metrics` dict with the newly computed values.

    """
    f_score = M.f1_score(
        torch.Tensor(gen[end_prompt:]),
        x[end_prompt:],
        num_classes=len(token2number),
        ignore_index=token2number["<PAD>"],
    ).item()
    metrics[f"{data_point['file']}-{data_point['patternStart']}"]["fscore"] = f_score
    ed_distance = M.edit_distance(
        legible_gen[end_prompt:], gt[end_prompt:], normalize_by_target=False
    )
    metrics[f"{data_point['file']}-{data_point['patternStart']}"]["edit"] = ed_distance
    ed_distance_normalized = M.edit_distance(legible_gen[end_prompt:], gt[end_prompt:])
    metrics[f"{data_point['file']}-{data_point['patternStart']}"]["nedit"] = (
        ed_distance_normalized
    )
    cond_check = M.conditioning_check(
        diagrams_per_onset,
        legible_gen,  # it has to include the first bar for proper onset determination
    )
    metrics[f"{data_point['file']}-{data_point['patternStart']}"]["diagrams"] = (
        cond_check
    )

    gmistakes = M.grammar_mistakes(legible_gen)
    metrics[f"{data_point['file']}-{data_point['patternStart']}"][
        "grammar_mistakes"
    ] = gmistakes

    texdistance = M.dist2dist(
        M.texture_distance(legible_gen, torch.Tensor(gen)), texture_distance
    )
    metrics[f"{data_point['file']}-{data_point['patternStart']}"]["texture"] = (
        texdistance
    )
    return metrics


def _get_diags_per_onsets(diagrams, meta):
    """_get_diags_per_onsets
    Compute the onset value for each diagram in the metadata list.

    Parameters
    ----------
    diagrams : List[str] or None
        List of diagrams as str like 'x.0.2.2.1.0', or None
    meta : Torch.Tensor
        Metadata tensor of shape [NUM_ONSETS, NUM_STRINGS] with manyhot values representing the authorized strings.

    Returns
    -------
    Dict[float, str]
        Dict with the diagram strings mapped to their onsets.

    """
    diagrams_per_onset = {}
    ons, strings = torch.nonzero(meta, as_tuple=True)
    row_to_cols = {}
    true_onsets = []
    for row, col in zip(ons.tolist(), strings.tolist()):
        if (
            col == C.NUM_STRINGS
        ):  # starts at 0 so NUM_STRINGS is actually the new_diag coeff
            true_onsets.append(row)
            continue
        if row not in row_to_cols:
            row_to_cols[row] = []
        row_to_cols[row].append(C.NUM_STRINGS - col)
    row_to_cols = {k: v for k, v in row_to_cols.items() if k in true_onsets}
    # Build a dictionary with onsets in ticks and diagrams as strings.
    for onset, strings in row_to_cols.items():
        diagram = ""
        for j in range(C.NUM_STRINGS, 0, -1):
            if diagrams is None:
                # if no text diagram is provided, just write open strings and muted strings
                diagram += "0" if j in strings else "x"
            else:
                diagram += diagrams[len(diagrams_per_onset)].split(".")[
                    C.NUM_STRINGS - j
                ]
            diagram += "."
        diagram = diagram[:-1]  # drop the last dot
        diagrams_per_onset[onset * TICKS_PER_QUARTERNOTE / 2] = diagram
    return diagrams_per_onset


def main(parser: ArgumentParser) -> int:
    """Generate continuations, compute evaluation metrics, and write JSON results."""
    # Retrieve CLI arguments
    args = parser.parse_args()
    print(args)
    # Seed everything
    SEED = C.RANDOM_SEED if args.random_seed is None else args.random_seed
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    OUTPATH = pathlib.Path(args.outpath)
    OUTPATH.mkdir(parents=True, exist_ok=True)
    if args.ref:
        (OUTPATH.parent / "ref").mkdir(exist_ok=True)
    with open(args.tok2num, "r") as f:
        token2number = json.load(f)
    number2token = {v: k for k, v in token2number.items()}
    number2token[-1] = "<IGNORE>"
    if (OUTPATH / "metrics.json").exists():
        with open(OUTPATH / "metrics.json", "r") as f:
            metrics = json.load(f)
        metrics = defaultdict(dict, metrics)
        print("Loaded existing metrics.json file!")
    else:
        metrics = defaultdict(dict)
    with open(args.data, "r") as f:
        data = json.load(f)
    dataset = TestingDataset(
        data,
        "test",
        token2number=token2number,
        length=C.SEQUENCE_LENGTH,
        with_modulo2=not args.disable_mod2,
        with_modulo4=not args.disable_mod4,
        with_texture=not args.disable_texture,
        quantize=args.quantize,
    )
    if args.baseline:
        model = SmartCopier(token2number, length=C.SEQUENCE_LENGTH, diagram_info=True)
    elif args.ref:
        model = lambda x: x
    else:
        model_config = GPT.get_default_config()
        model_config.model_type = C.MODEL_TYPE
        model_config.vocab_size = len(token2number)
        model_config.block_size = dataset.get_block_size()
        model_config.padding_value = token2number["<PAD>"]
        if args.preattention:
            model = PreAttentionDiagramModel(
                model_config,
                C.CONDITIONING_SIZE,
                C.EMBEDDING_SIZE,
                C.DIAG_MATRIX_SIZE,
                C.EMBEDDING_SIZE,
            )
        else:
            model = GPT(model_config)
        model.load_state_dict(
            torch.load(
                args.sourcepath,
                map_location=(
                    torch.device("cuda")
                    if torch.cuda.is_available()
                    else torch.device("cpu")
                ),
            )
        )
        model.eval()

    if args.numsamples is None:
        max_samples = len(dataset)
    else:
        max_samples = min(len(dataset), args.numsamples)

    for i in range(max_samples):
        filepath = (
            OUTPATH / f"{dataset.data[i]['file']}-{dataset.data[i]['patternStart']}.gp5"
        )
        if filepath.with_suffix(".tokens.txt").exists():
            continue
        x, y, cond, ref_cond, meta = dataset[i]
        data_point = dataset.data[i]
        bars = torch.argwhere(x == token2number["<bar>"])
        end_prompt = bars[1, 0].item()
        prompt = x[:end_prompt]
        labels = data_point["chordLabels"]
        diagrams = dataset.data[i]["chordDiagrams"]
        # Merging diagram info from metadata
        diagrams_per_onset = _get_diags_per_onsets(diagrams, meta)

        if not args.ref:
            with torch.no_grad():
                generation = model.generate(
                    prompt,
                    max_new_tokens=C.MAX_GENERATION - len(prompt),
                    conditioning=cond,
                    meta=meta
                    if (not args.pretrained or not args.preattention)
                    else None,
                    diagrams_per_onset=diagrams_per_onset,
                    until_token=token2number["<end>"],
                    do_sample=True,
                    temperature=args.temperature,
                    top_k=args.topK if args.topK > 0 else None,
                    top_p=args.topP,
                    zero_unwanted_probs=args.zeroprob,
                    number2token=number2token,
                )
        else:
            generation = x[None, :]
        gen = generation.tolist()[0]
        legible_gen = [number2token[t] for t in gen]
        try:
            legible_gen = legible_gen[: legible_gen.index("<end>") + 1]
        except:
            print("Missing <end> token")
            continue
        x_tok = [number2token[t] for t in x.tolist()]
        x_no_ignore = [t for t in x_tok if t != "<PAD>"]
        gt = x_no_ignore
        try:
            metrics = _add_metrics(
                gen,
                legible_gen,
                gt,
                x,
                data_point,
                metrics,
                end_prompt,
                diagrams_per_onset,
                token2number,
                ref_cond[C.MODULO_COND_SIZE :],
            )
        except:
            print(f"There was some error when processing datapoint: {data_point}")
            print(f"Generation was: \n{legible_gen}")
            raise
        if args.gp5:
            try:
                generate_gp5_from_tokens(
                    legible_gen,
                    filepath,
                    diagrams=diagrams,
                    labels=labels,
                    with_frets=False,
                    meta=meta,
                    diag_per_onset=diagrams_per_onset,
                )
                generate_gp5_from_tokens(
                    legible_gen,
                    OUTPATH
                    / f"{dataset.data[i]['file']}-{dataset.data[i]['patternStart']}-withFrets.gp5",
                    diagrams=diagrams,
                    labels=labels,
                    with_frets=True,
                    meta=meta,
                    diag_per_onset=diagrams_per_onset,
                )
            except:
                print("There was some error when building the gp5 file. Skipping.")
        with open(
            OUTPATH / f"{data_point['file']}-{data_point['patternStart']}.tokens.txt",
            "w",
        ) as f:
            json.dump(legible_gen, f)
        with open(OUTPATH / "metrics.json", "w") as f:
            json.dump(metrics, f, indent="\t")
    # Average the metrics
    metrics["average"] = _average_metrics(metrics)
    metrics["stdev"] = _stdev_metrics(metrics)
    print("Average performance metrics are as follows:")
    for k, v in metrics["average"].items():
        print(f"{k}: {v} ± {metrics['stdev'][k]}\n")
    print(
        "The metrics values are written down in the output folder, in the metrics.json file."
    )
    with open(OUTPATH / "metrics.json", "w") as f:
        json.dump(metrics, f, indent="\t")
    return 0


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Generate continuations on test set while computing metrics.",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-s",
        "--sourcepath",
        type=str,
        required=False,
        help="Path to checkpoint to load.",
    )
    parser.add_argument(
        "-p",
        "--pretrained",
        action="store_true",
        help="Flag to use a pretrained model instead of a finetuned one.",
    )
    parser.add_argument(
        "-b",
        "--baseline",
        action="store_true",
        help="Use baseline instead of a trained model.",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="gpt-nano",
        help="Default GPT configuration to use.",
    )
    parser.add_argument(
        "-P",
        "--preattention",
        action="store_true",
        help="Use preattention model.",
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
        "-r",
        "--ref",
        action="store_true",
        help="Also generate reference files.",
    )
    parser.add_argument(
        "-d", "--data", type=str, required=True, help="Path to test set."
    )
    parser.add_argument(
        "-o",
        "--outpath",
        type=str,
        required=True,
        help="Path to save generated files (tokens, images...).",
    )
    parser.add_argument(
        "-t",
        "--tok2num",
        type=str,
        required=True,
        help="Path to token2number.json",
    )
    parser.add_argument(
        "-q",
        "--quantize",
        type=int,
        default=None,
        help="Number of decimals to round values as in round().",
    )
    parser.add_argument(
        "-K", "--topK", type=int, default=5, help="k value for top-k sampling."
    )
    parser.add_argument(
        "--topP",
        type=float,
        default=None,
        help="probability threshold to perform nucleus sampling, aka top-P sampling.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Random seed value for everything. If not set here, the value is taken from config.py",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature value for generating tokens. The closer to 0, the more deterministic the results are. 1 means that the logits are unaltered.",
    )
    parser.add_argument(
        "-N",
        "--numsamples",
        type=int,
        default=None,
        help="Run the inference loop only on N samples. Good for short debug runs.",
    )
    parser.add_argument(
        "-z",
        "--zeroprob",
        action="store_true",
        help="Zero-out unwanted probabilities when generating.",
    )
    parser.add_argument(
        "-gp5",
        "--gp5",
        action="store_true",
        help="Generate gp5 files corresponding to the tokens.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose output."
    )
    sys.exit(main(parser))
