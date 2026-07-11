from math import ceil

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

import config as C


class PreTrainDataset(Dataset):
    """
    Dataset for Pretraining a bar prediction model.
    Total Size is 1024, it will discard anything above that.
    Each token is an int, with -1 being <IGNORE>
    and 500 being <PAD>
    """

    def __init__(
        self,
        data,
        split,
        token2number: dict[str, int],
        length: int = 1024,
        with_modulo2: bool = False,
        with_modulo4: bool = False,
        with_texture: bool = False,
        num_bars: int = 4,
        quantize: int | None = None,
    ):
        """Initialize a fixed-length dataset from one named data split."""
        assert split in {"train", "val", "test"}
        self.split = split
        self.length = length
        self.token2number = token2number
        self.num_tokens = len(self.token2number)
        self.data = self.clean_data(data)
        self.ignore_token = -1
        self.pad_token = self.token2number["<PAD>"]
        self.start_token = self.token2number["<start>"]
        self.end_token = self.token2number["<end>"]
        self.with_modulo2 = with_modulo2
        self.with_modulo4 = with_modulo4
        self.with_texture = with_texture
        self.quantize = quantize

    def clean_data(self, data: list[dict], buffer_size: int = 0):
        """
        Data should already have no duplicates.
        This method just removes patterns that are
        too long.
        """
        if isinstance(data, dict):
            data = data.values()
        b4 = len(data)
        data = [
            p
            for p in data
            if (
                (len(p["tokensPrompt"]) + len(p["tokensAnswer"]))
                <= (self.length - buffer_size)
            )
        ]
        print(f"{len(data) - b4} samples were discarded for their length")
        return data

    def __len__(self):
        """Return the number of length-valid patterns in the split."""
        return len(self.data)

    def get_vocab_size(self):
        """Return the number of entries in the token vocabulary."""
        return self.num_tokens

    def get_block_size(self):
        """Return the sequence length expected by the model."""
        return self.length

    def __getitem__(self, idx):
        """Return shifted token inputs, targets, and optional conditioning."""
        cond = torch.Tensor()
        # one hot if 0 or 1
        cond_modulo2 = torch.Tensor([0, 0])
        if self.with_modulo2:
            cond_modulo2[self.data[idx]["measure_numbers_mod2"][0]] = 1
        cond = torch.concat([cond, cond_modulo2])
        # one hot for 0,1,2,3
        cond_modulo4 = torch.Tensor([0, 0, 0, 0])
        if self.with_modulo4:
            cond_modulo4[self.data[idx]["measure_numbers_mod4"][0]] = 1
        cond = torch.concat([cond, cond_modulo4])
        # 2 floats per bar for horizontal and vertical distance to prompt
        cond_texture = torch.zeros(2 * 3)
        if self.with_texture:
            for i in range(3):
                if self.quantize is not None:
                    cond_texture[2 * i] = round(
                        self.data[idx]["texture_distance"][f"{i + 2}-1"]["horizontal"],
                        self.quantize,
                    )
                    cond_texture[2 * i + 1] = round(
                        self.data[idx]["texture_distance"][f"{i + 2}-1"]["vertical"],
                        self.quantize,
                    )
                else:
                    cond_texture[2 * i] = self.data[idx]["texture_distance"][
                        f"{i + 2}-1"
                    ]["horizontal"]
                    cond_texture[2 * i + 1] = self.data[idx]["texture_distance"][
                        f"{i + 2}-1"
                    ]["vertical"]
        cond = torch.concat([cond, cond_texture])
        # first measure
        tokensPrompt = self.data[idx]["tokensPrompt"]
        input = tokensPrompt
        input[0] = self.start_token
        input = torch.Tensor(input)
        # expected output i.e.: next 3 bars
        tokensAnswer = self.data[idx]["tokensAnswer"]
        output = tokensAnswer
        output[-1] = self.end_token
        output = torch.Tensor(output)
        # pad to length+1 so that the final vector is size length
        output = F.pad(
            output,
            (0, (self.length) - len(output) - len(input) + 1),
            mode="constant",
            value=self.pad_token,
        )

        # concatenate the prompt and the solution
        cat = torch.cat((input, output), dim=0)

        # the inputs to the transformer will be the offset sequence
        x = cat[:-1].clone().to(torch.long)
        y = cat[1:].clone().to(torch.long)
        # we only want to predict at output locations, mask out the loss at the input locations
        # length(prompt)-1 because we skip the first element (can't predict out of nothing)
        y[: len(input) - 1] = self.ignore_token
        if len(cond) > 0 and (
            self.with_modulo2 or self.with_modulo4 or self.with_texture
        ):
            return x, y, cond
        return x, y


class FineTuneDataset(PreTrainDataset):
    """Dataset that adds chord-diagram metadata for finetuning."""

    def __init__(
        self,
        data,
        split,
        token2number,
        length,
        with_modulo2: bool = False,
        with_modulo4: bool = False,
        with_texture: bool = False,
        num_bars: int = 4,
        quantize: int | None = None,
    ) -> None:
        """Initialize a finetuning dataset with optional conditioning features."""
        super().__init__(data, split, token2number, length, quantize=quantize)
        self.with_modulo2 = with_modulo2
        self.with_modulo4 = with_modulo4
        self.with_texture = with_texture
        self.data = self.clean_data(self.data)
        self.token2number = token2number
        self.num_bars = num_bars
        self.ticks = C.TICKS  # num ticks per quarter note
        assert split in ["train", "val", "test"]

    def check_num_diagrams(self, data):
        """Keep only patterns containing exactly four chord diagrams."""
        self.data = [d for d in data if len(d["chordDiagrams"]) == 4]

    def diagram2tensor(self, diagram: str):
        """Convert an ``x``/played chord diagram into a binary tensor."""
        diag = diagram.split(".")
        diag = [0 if c == "x" else 1 for c in diag]
        return torch.tensor(diag, dtype=torch.int)

    def __getitem__(self, index):
        """Return tokens, targets, conditioning, and diagram metadata."""
        if self.with_modulo2 or self.with_modulo4 or self.with_texture:
            x, y, cond = super().__getitem__(index)
        else:
            cond = None
            x, y = super().__getitem__(index)
        # Conditioning is missing, let's add it
        meta = torch.zeros(
            (
                self.num_bars * 2 * C.NUM_BEATS,  # number of eighth notes
                C.NUM_STRINGS + 1,
            )  # number of strings + 1 row for stating that it's a new diagram
        )
        for d in range(len(self.data[index]["chordDiagrams"])):
            onset = self.data[index]["chordOffsets"][d]
            eighth_note = ceil(onset * 2)
            if eighth_note >= 32:
                eighth_note = 31
            diagram_tensor = self.diagram2tensor(self.data[index]["chordDiagrams"][d])
            meta[eighth_note] = torch.cat((diagram_tensor, torch.tensor([1])), 0)
            meta[eighth_note + 1 :] = torch.cat((diagram_tensor, torch.tensor([0])), 0)
        if cond is not None:
            return x.long(), y.long(), cond, meta
        return x.long(), y.long(), meta

    def get_vocab_size(self):
        """Return the number of entries in the finetuning vocabulary."""
        return len(self.token2number)


class TestingDataset(FineTuneDataset):
    """Finetuning dataset that exposes both requested and full conditioning."""

    def __init__(
        self,
        data,
        split,
        token2number,
        length,
        with_modulo2: bool = False,
        with_modulo4: bool = False,
        with_texture: bool = False,
        num_bars: int = 4,
        quantize: int | None = None,
    ) -> None:
        """Initialize a test dataset and remember its original conditioning flags."""
        super().__init__(
            data,
            split,
            token2number,
            length,
            quantize=quantize,
            with_modulo2=with_modulo2,
            with_modulo4=with_modulo4,
            with_texture=with_texture,
            num_bars=num_bars,
        )
        self.conditioning = (with_modulo2, with_modulo4, with_texture)

    def enable_all_conditioning(self):
        """Enable modulo and texture conditioning for reference generation."""
        self.with_modulo2 = True
        self.with_modulo4 = True
        self.with_texture = True

    def reset_conditioning(self):
        """Restore the conditioning flags supplied at construction time."""
        self.with_modulo2, self.with_modulo4, self.with_texture = self.conditioning

    def __getitem__(self, index):
        """Return requested conditioning, full reference conditioning, and metadata."""
        if self.with_modulo2 or self.with_modulo4 or self.with_texture:
            x, y, cond, meta = super().__getitem__(index)
        else:
            x, y, meta = super().__getitem__(index)
            cond = None
        self.enable_all_conditioning()
        _, _, ref_cond, _ = super().__getitem__(index)
        return x, y, cond, ref_cond, meta
