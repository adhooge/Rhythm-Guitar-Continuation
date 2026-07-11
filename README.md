# Rhythm Guitar Continuation

This repository contains the models and evaluation code for the following paper:

D'Hooge, A., Déguernel, K., and Bigo, L. "Rhythm Guitar Tablature Continuation through Data-Driven Picking Pattern Generation", accepted for publication at TISMIR.


## Environment

The supported environment is Python 3.10. Conda users can create it with:

```bash
conda env create -f environment.yml
conda activate picking-pattern-generation
```

Pip users can instead run `python -m pip install -r requirements.txt`. Training is intended for a CUDA-capable GPU. Select the PyTorch build appropriate for the target CUDA driver before installing the remaining dependencies when the default pip build is unsuitable. CPU inference is supported, but full evaluation can take several minutes.

## Data and Checkpoints

The preprocessed project data is available from [Zenodo record 21304818](https://zenodo.org/records/21304818). Contact the authors for help processing another dataset or reproducing the preprocessing format expected by the loaders in `mingpt/dataset.py`.

Six public checkpoint state dictionaries are included in `checkpoints/public/`. See [CHECKPOINTS.md](CHECKPOINTS.md) for filenames, configurations, and training stages.

The vocabulary is stored in `token2number.json`. Dataset splits should provide the JSON structures expected by `PreTrainDataset`, `FineTuneDataset`, and `TestingDataset`.

The tablatures and video excerpts shown to the participants of the user study, as well as their answers, are available in the `user_study/` folder.

## Training

Pretrain a model from split files, then finetune it from the resulting checkpoint:

```bash
python -m mingpt.pretraining --model gpt-nano \
  -s path/to/pretraining/splits -d checkpoints/pretrain \
  -t token2number.json --preattention
python -m mingpt.finetuning -t token2number.json \
  -S path/to/finetuning/splits -c checkpoints/pretrain/model.pt \
  -d checkpoints/finetuned -P -L 0.01
```

Use `python -m mingpt.pretraining --help` and `python -m mingpt.finetuning --help` for all conditioning, seed, patience, and checkpoint options.

## Inference and Evaluation

`mingpt.testing` generates continuations and writes token outputs, optional `.gp5` files, and `metrics.json` to the requested output directory:

```bash
python -m mingpt.testing -d data/refine_subset/test.json \
  -o results/dl -t token2number.json -q 2 -P \
  -s checkpoints/public/dl.pt -gp5
python -m mingpt.testing -d data/refine_subset/test.json \
  -o results/rule-based -t token2number.json -q 2 -b
```

Use `-N 2` for a short smoke run. Compare paired result JSON files with:

```bash
python result_plots.py results/
```

The script computes metric comparisons and writes its plots and CSV output to the current directory.

## Licenses

- The code in this repository is released under the [GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0.en.html).
- The user-study database is released under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/). See `DATA_LICENSE`.
- The preprocessed project data, excluding the unshared DadaGP dataset, is released under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license](https://creativecommons.org/licenses/by-nc-sa/4.0/) and is available from [Zenodo record 21304818](https://zenodo.org/records/21304818).

## Project Layout

- `mingpt/`: datasets, models, training, generation, and metrics.
- `config.py`, `token2number.json`: shared model constants and vocabulary.
- `pyguitarpro.py`: conversion from generated tokens to Guitar Pro files.
- `result_plots.py`: paired statistical evaluation and plotting.