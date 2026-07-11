import warnings
from collections import defaultdict

import torch
import torch.nn as nn

import config as C


def take_closest(number, l):
    """Return the value in ``l`` numerically closest to ``number``."""
    return min(l, key=lambda x: abs(x - number))


class SmartCopier(nn.Module):
    """
    Baseline model that will take the input prompt
    and copy it "smartly" i.e. just changing strings
    when necessary.
    """

    def __init__(
        self,
        token2number: dict[str, int],
        length: int,
        diagram_info: bool = False,
        *args,
        **kwargs,
    ) -> None:
        """__init__.

        Args:
            self:
            token2number (dict[str, int]): token2number dict so that the module
            can store which tokens represent strings and diagram info.
            length (int): length of a sequence (in tokens);
            diagram_info (bool=False): is there chord diagram information in the prompt.
            if True, it is detected based on the <meta> and <start> tokens
            if False, copy is simply repeated until 4 bars are obtained
            args:
            kwargs:

        Returns:
            None:
        """
        super().__init__(*args, **kwargs)
        self.string_tokens = {
            k: int(v) for k, v in token2number.items() if "string" in k
        }
        self.token2number = token2number
        self.number2token = {int(v): k for k, v in self.token2number.items()}
        self.length = length
        self.diagram_info = diagram_info
        self.ignore_token = -1
        self.pad_token = token2number["<PAD>"]
        self.start_token = token2number["<start>"]
        self.end_token = token2number["<end>"]
        self.bar_token = token2number["<bar>"]
        self.ticks = 12

    def forward(
        self,
        idx,
        targets=None,
        conditioning=None,
        diag_per_o: dict | None = None,
    ):
        """Copy the prompt across four bars, adapting strings to diagrams."""
        prompt_start = torch.argwhere(idx == self.bar_token)[0, 0]
        prompt = idx[prompt_start:]
        out = prompt.detach().clone()
        if diag_per_o is not None:
            diag_per_o = {k / self.ticks: v for k, v in diag_per_o.items()}
            bar1 = out[out != self.pad_token]
            bar1_offset = self._bar_end_offset(bar1)
            bar2 = bar1.clone()
            bar2 = self._fix_strings(
                bar2,
                diag_per_o,
                ref_onset=4,
                shift_onset=bar1_offset - C.NUM_BEATS,
            )
            bar2_offset = self._bar_end_offset(bar2)
            bar3 = bar1.clone()
            bar3 = self._fix_strings(
                bar3,
                diag_per_o,
                ref_onset=8,
                shift_onset=bar2_offset - C.NUM_BEATS,
            )
            bar3_offset = self._bar_end_offset(bar3)
            bar4 = bar1.clone()
            bar4 = self._fix_strings(
                bar4,
                diag_per_o,
                ref_onset=12,
                shift_onset=bar3_offset - C.NUM_BEATS,
            )
            bar2 = torch.cat([torch.tensor(self.bar_token)[None], bar2], dim=0)
            bar3 = torch.cat([torch.tensor(self.bar_token)[None], bar3], dim=0)
            bar4 = torch.cat([torch.tensor(self.bar_token)[None], bar4], dim=0)
            out = torch.cat(
                [
                    torch.tensor(self.start_token)[None],
                    bar1,
                    bar2,
                    bar3,
                    bar4,
                    torch.tensor(self.end_token)[None],
                ],
                dim=0,
            )
        else:
            out = out.repeat(1, 4)[0]
        return out

    def _bar_end_offset(self, bar_tokens) -> float:
        """Return the final beat offset represented by one bar of tokens."""
        if len(bar_tokens) == 0:
            return 0.0
        if type(bar_tokens[0]) is not str:
            bar_tokens = [self.number2token[t.item()] for t in bar_tokens]
        offset = 0.0
        for t in bar_tokens:
            if "onset" in t:
                offset = int(t.split(":")[-1]) / C.TICKS
            elif "duration" in t:
                offset += int(t.split(":")[-1]) / C.TICKS
        return offset

    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=None,
        do_sample=False,
        top_k=None,
        top_p=None,
        until_token=None,
        conditioning=None,
        meta=None,
        diagrams_per_onset=None,
        zero_unwanted_probs: bool = False,
        number2token: None = None,
        **kwargs,
    ):
        """Generate with the baseline while matching the GPT API."""
        return self.forward(idx, diag_per_o=diagrams_per_onset)[None, :]

    def __match_same_strings(self, previous, next):
        """Build a string-mapping function for diagrams with equal string counts."""
        previous_bass = max(previous)
        next_bass = max(next)
        previous_high = min(previous)
        next_high = min(next)
        return (
            lambda x: (
                next_high
                if x < previous_high
                else (
                    next_bass
                    if x > previous_bass
                    else (
                        take_closest(
                            x, next
                        )  # required if there was a diag on prompt but a string OoD is played
                        if x
                        not in previous  # test is here to avoid an error but it's actually
                        else next[previous.index(x)]  # the last option
                    )
                )
            )
        )

    def __match_more_strings(self, previous, next):
        """Build a mapping when the target diagram uses more strings."""
        previous_bass = max(previous) if len(previous) > 0 else 6
        next_bass = max(next)
        previous_high = min(previous) if len(previous) > 0 else 1
        next_high = min(next)
        return lambda x: (
            next_bass
            if x >= previous_bass
            else (
                next_high
                if x < previous_high
                else (
                    take_closest(x, next)
                    if x not in previous
                    else next[previous.index(x) - len(previous)]
                )
            )
        )

    def _matching_function(self, previous_strings, next_strings):
        """Select a string-mapping strategy for two adjacent diagrams."""
        previous_strings = sorted(previous_strings, reverse=True)
        next_strings = sorted(next_strings, reverse=True)
        if len(previous_strings) == len(next_strings):
            return self.__match_same_strings(previous_strings, next_strings)
        elif len(previous_strings) < len(next_strings):
            return self.__match_more_strings(previous_strings, next_strings)
        else:
            previous_bass = max(previous_strings)
            next_bass = max(next_strings)
            previous_high = min(previous_strings)
            next_high = min(next_strings)
            return lambda x: (
                next_bass
                if x >= previous_bass
                else (
                    take_closest(x, next_strings)
                    if x not in previous_strings
                    else (
                        (
                            next_strings[
                                previous_strings.index(x) - len(previous_strings)
                            ]
                            if x < ((previous_high + previous_bass) / 2)
                            else next_strings[previous_strings.index(x)]
                        )
                        if previous_strings.index(x) < len(next_strings)
                        else next_strings[-1]
                    )
                )
            )

    def _clean_duplicates(self, tokens):
        """Remove duplicate onset-duration-string triplets while preserving order."""
        out = []
        added_notes = []
        for i in range(len(tokens) // 3):
            o, d, s = tokens[i * 3 : (i + 1) * 3]
            if (o, d, s) not in added_notes:
                out += [o, d, s]
                added_notes.append((o, d, s))
        return out

    def _diagram_to_strings(self, diag: str) -> list[int]:
        """Convert a textual diagram into its played string numbers."""
        strings = diag  # 'x.x.0.2.3.2'
        strings = strings.split(".")  # ['x', 'x', '0', '2', '3', '2']
        strings = [0 if v == "x" else 1 for v in strings]  # [0,0,1,1,1,1]
        strings = [6 - i for i, e in enumerate(strings) if int(e) != 0]  # [4,3,2,1]
        return strings

    def _fix_strings(
        self,
        tensor,
        diagrams_per_onset,
        ref_onset: float = 0.0,
        shift_onset: float = 0.0,
        measure_duration: float = 4.0,
    ):
        """Adapt a copied bar's strings to the diagrams active at each onset."""
        diagrams_per_onset = dict(sorted(diagrams_per_onset.items()))
        diagram_onsets = list(diagrams_per_onset.keys())
        first_bars = [o for o in diagram_onsets if o < 4]
        # drop <bar> tokens that will mess up the processing
        tensor_no_bars = tensor[tensor != self.bar_token]
        previous_strings = []
        next_strings = None
        if diagram_onsets[0] > 0:
            # no diagram on first beat
            # Check what strings are used currently
            first_diag = diagram_onsets[0]
            if first_diag > 4:
                limit = 4 * self.ticks
            else:
                limit = int(first_diag * self.ticks)
            for i in range(len(tensor_no_bars) // 3):
                o, d, s = tensor_no_bars[i * 3 : (i + 1) * 3]
                if int(self.number2token[o.item()].split(":")[1]) >= limit:
                    break
                previous_strings.append(s)
            previous_strings = [
                self.number2token[t.item()]
                for t in previous_strings
                if t != C.REST_TOKEN  # drop "rest" tokens
            ]
            previous_strings = [int(t.split(":")[1]) for t in previous_strings]
            previous_strings = list(set(previous_strings))
        elif len(previous_strings) == 0:
            # can happen if first diagram is not on first beat, but there are only rests before it
            diag = diagrams_per_onset[diagram_onsets[0]]
            previous_strings = self._diagram_to_strings(diag)
        onset_num = None
        # get current diagram
        for i, o in enumerate(diagram_onsets):
            if o == ref_onset:
                onset_num = i
                break
            elif o > ref_onset:
                # if current diagram is after measure start
                # measure starts with previous diagram
                # or first diagram
                onset_num = i - 1 if i > 0 else 0
                break
        if onset_num is None:
            # current diagram occured before measure
            onset_num = len(diagram_onsets) - 1
        elif diagram_onsets[onset_num] > ref_onset:
            # there is no diagram referring to current measure point
            next_strings = previous_strings
        # Next strings
        if next_strings is None:
            next_strings = self._diagram_to_strings(
                diagrams_per_onset[diagram_onsets[onset_num]]
            )
            onset_num += 1
        # Make the matching from one diagram to the other
        match_function = self._matching_function(previous_strings, next_strings)
        notes_by_onsets = defaultdict(list)
        for i in range(len(tensor_no_bars) // 3):
            o, d, s = tensor_no_bars[3 * i : 3 * i + 3]
            notes_by_onsets[o.item()].append((d.item(), s.item()))
        notes_by_onsets = dict(sorted(notes_by_onsets.items()))
        out = []
        new_notes_by_onsets = {}
        if shift_onset > 0:
            # shift notes until end of previous tied notes
            if sorted(notes_by_onsets.keys())[0] < C.MIN_ONSET_TOKEN + shift_onset:
                shift_onset = int(shift_onset * C.TICKS)
                notes_by_onsets = {
                    o + shift_onset: v
                    for o, v in notes_by_onsets.items()
                    if o + shift_onset <= C.MAX_ONSET_TOKEN
                }
        for o, val in notes_by_onsets.items():
            onset = int(self.number2token[o].split(":")[-1]) / self.ticks
            if len(first_bars) > 0:
                for od in first_bars:
                    if onset >= od:
                        # we must update previous_strings
                        diag = diagrams_per_onset[od]
                        previous_strings = self._diagram_to_strings(diag)
                        match_function = self._matching_function(
                            previous_strings, next_strings
                        )
            onset_num = None
            for z, nonset in enumerate(diagram_onsets):
                if onset + ref_onset < nonset:
                    onset_num = z - 1
                    break
            if onset_num is None:
                onset_num = -1
                next_strings = None
            elif onset_num == -1:
                # first diagram happens after current onset
                next_strings = previous_strings
            else:
                next_strings = None
            if next_strings is None:
                diag = diagrams_per_onset[diagram_onsets[onset_num]]  # 'x.x.0.2.3.2'
                next_strings = self._diagram_to_strings(diag)
                match_function = self._matching_function(previous_strings, next_strings)
            if len(val) >= len(previous_strings):
                # can be above if previous strings had a dead note in diagram
                # all strings are played so lets reproduce that
                # but let's check that duration is always the same
                duration = None
                for d, s in val:
                    if duration is None:
                        duration = d
                    elif duration != d:
                        warnings.warn(
                            f"Duration on the same onset changed from {duration} to {d}.",
                            Warning,
                        )
                new_notes_by_onsets[o] = []
                # if it's okay, now let's add tokens for all the strings
                for s in sorted(next_strings):
                    new_notes_by_onsets[o].append((duration, s))
                for d, s in new_notes_by_onsets[o]:
                    out += [o, d, s]
            else:
                # just iterate over notes at an onset and add them after converting the string
                for d, s in val:
                    out.append(o)
                    out.append(d)
                    out.append(match_function(s) if s != 0 else 0)
                    if match_function(s) not in next_strings:
                        raise ValueError(
                            f"baseline wants to play {s} at {match_function(s)} which doesn't exist in next_strings ({next_strings})"
                        )
        out = self._clean_duplicates(out)
        return torch.tensor(out)
