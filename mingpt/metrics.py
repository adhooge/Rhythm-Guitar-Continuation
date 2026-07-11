from statistics import mean, stdev

import numpy as np
import torch
from torchmetrics.classification import (
    MulticlassF1Score,
)

import config as C
from mingpt.token_types import TokenType, token_type


def dist2dist(dist1: list[float], dist2: list[float]):
    """Return the L1 distance between two numeric distance descriptors."""
    return np.sum(np.abs(np.array(dist1) - np.array(dist2)))


def f1_score(input, target, num_classes, ignore_index: int = 500):
    """Compute multiclass F1 after padding unequal token sequences."""
    F1Score = MulticlassF1Score(num_classes=num_classes, ignore_index=ignore_index)
    if len(input) < len(target):
        input = torch.nn.functional.pad(
            input, (0, len(target) - len(input)), "constant", ignore_index
        )
    elif len(input) > len(target):
        target = torch.nn.functional.pad(
            target, (0, len(input) - len(target)), "constant", ignore_index
        )
    return F1Score(input, target)


def onset_set(tokens):
    """Return the integer onset positions present in a token sequence."""
    out = set()
    for t in tokens:
        if "onset" in t:
            o = int(t.split(":")[-1])
            out.add(o)
    return out


def onset_hamming_distance(input, target):
    """Count onset positions present in only one of two sequences."""
    onsets_in = onset_set(input)
    onsets_tg = onset_set(target)
    return len(onsets_in.__xor__(onsets_tg))


## Below: Distances inspired by [Couturier et al. 2023]


def vertical_metrics(
    tokens,
    total_duration: int = C.NUM_BEATS * C.TICKS,
    beat_duration: int = C.TICKS,
    total_strings: int = C.NUM_STRINGS,
):
    """Summarize chord thickness, variation, and string centroids."""
    notes_per_onset = {}
    current_onset = None
    for t in tokens:
        if "onset" in t:
            current_onset = int(t.split(":")[-1])
            if current_onset not in notes_per_onset.keys():
                notes_per_onset[current_onset] = []
        elif "string" in t:
            notes_per_onset[current_onset].append(t.split(":")[-1])
        elif t == "rest":
            notes_per_onset[current_onset].append(-1)
    thickness = []
    list_num_strings = []
    centroids = []
    for i in range(len(notes_per_onset.keys())):
        try:
            duration = (
                list(notes_per_onset.keys())[i + 1] - list(notes_per_onset.keys())[i]
            )
        except IndexError:
            duration = total_duration - list(notes_per_onset.keys())[i]
        strings_played = [s for s in list(notes_per_onset.values())[i] if int(s) != -1]
        if len(strings_played) == 0:
            # It's just a rest, ignore it for vertical metric
            continue
        num_strings = len(strings_played)
        string_centroid = mean(map(int, strings_played)) / total_strings
        centroids.append(string_centroid)
        num_strings /= total_strings
        thickness.append(num_strings * duration / beat_duration)
        list_num_strings.append(num_strings)
    return (
        mean(thickness) if len(thickness) > 0 else 0,
        stdev(list_num_strings) if len(list_num_strings) > 1 else 0,
        mean(centroids) if len(centroids) > 0 else 0,
    )


def vertical_distance(tokens1, tokens2):
    """Compare vertical texture summaries, returning NaN on malformed input."""
    try:
        mean1, std1, cen1 = vertical_metrics(tokens1)
        mean2, std2, cen2 = vertical_metrics(tokens2)
        return (mean1 - mean2) + (std1 - std2) + (cen1 - cen2)
    except:
        # There was some issue in computing the distances
        # it likely means that the sequences are ill-formed. just returning NaN.
        return float("NaN")


def horizontal_metrics(
    tokens, beat_duration: int = C.TICKS, num_beats: int = C.NUM_BEATS
):
    """Summarize onset density per beat and spacing variation."""
    current_beat = 0
    num_onsets_per_beat = [0] * num_beats
    previous_onset = None
    duration_between_onsets = []
    already_seen_onsets = set()
    for t in tokens:
        if "onset" in t:
            o = int(t.split(":")[-1])
            if o >= (current_beat + 1) * beat_duration:
                current_beat += 1
            if o not in already_seen_onsets:
                # do this to avoid overcounting large chords
                already_seen_onsets.add(o)
                num_onsets_per_beat[current_beat] += 1
            if previous_onset is not None and o not in already_seen_onsets:
                duration_between_onsets.append((o - previous_onset) / beat_duration)
            previous_onset = o
    return mean(num_onsets_per_beat) if len(num_onsets_per_beat) > 0 else 0, (
        stdev(duration_between_onsets) if len(duration_between_onsets) > 1 else 0
    )


def horizontal_distance(tokens1, tokens2):
    """Compare horizontal texture summaries, returning NaN on malformed input."""
    try:
        mean1, std1 = horizontal_metrics(tokens1)
        mean2, std2 = horizontal_metrics(tokens2)
        return mean1 - mean2 + std1 - std2
    except:
        return float("NaN")


def texture_distance(tokens, numbers):
    """
    Compute the list of horizontal and vertical distance
    from each bar to the first in the provided token sequence
    """
    bar_boundaries = torch.argwhere(numbers == C.BAR_TOKEN)[:, 0].tolist()
    bar_boundaries.append(len(tokens))
    bars = [
        tokens[bar_boundaries[i] : bar_boundaries[i + 1]]
        for i in range(len(bar_boundaries) - 1)
    ]
    num_bars = len(bars)
    vertical_distances = [
        vertical_distance(bars[i], bars[0]) for i in range(1, num_bars)
    ]
    horizontal_distances = [
        horizontal_distance(bars[i], bars[0]) for i in range(1, num_bars)
    ]
    distances = []
    for i in range(num_bars - 1):
        distances.append(horizontal_distances[i])
        distances.append(vertical_distances[i])
    if len(distances) < 2 * (C.NUM_BARS - 1):
        while len(distances) < 2 * (C.NUM_BARS - 1):
            distances.append(np.abs(np.array(list(horizontal_metrics(bars[0])))).sum())
            distances.append(np.abs(np.array(list(vertical_metrics(bars[0])))).sum())
    elif len(distances) > 2 * (C.NUM_BARS - 1):
        while len(distances) > 2 * (C.NUM_BARS - 1):
            distances.pop()
            distances.pop()
    return distances


def grammar_mistakes(tokens):
    """Count token-order and bar-count violations after the prompt bars."""
    errors = 0

    def _expected_next(ttype):
        """Return the token type expected after ``ttype``."""
        try:
            nxt = TokenType(ttype.value + 1)
        except ValueError:
            # Go back to start
            nxt = TokenType.ONSET
        return nxt

    bar_count = 0
    previous = TokenType.META
    for i, t in enumerate(tokens):
        if t == C.END_TOKEN_STR:
            if (i + 1) == len(tokens):
                # finished!
                break
            if tokens[i + 1] != C.PAD_TOKEN_STR:
                # Not actual end
                errors += 1
                # act as if this token doesn't exist
                continue
        current = token_type(t)
        if t == C.PAD_TOKEN_STR:
            continue
        if t == "<bar>":
            bar_count += 1
        if bar_count < 2:
            previous = current
            continue
        if previous == TokenType.META:
            if current != TokenType.ONSET and current != TokenType.META:
                errors += 1
        else:
            if current == TokenType.META:
                previous = current
                continue
            if current != _expected_next(previous):
                errors += 1
        previous = current
    errors += abs(C.NUM_BARS - bar_count)
    return errors


def edit_distance(input, target, normalize_by_target: bool = True):
    """Compute Levenshtein distance, optionally normalized by target length."""
    dist = _levenshteinDistance(input, target)
    if normalize_by_target:
        dist = dist / len(target)
    return dist


def _levenshteinDistance(s1, s2):
    """Compute the unnormalized Levenshtein distance between two sequences."""
    if len(s1) > len(s2):
        s1, s2 = s2, s1

    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2 + 1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                distances_.append(distances[i1])
            else:
                distances_.append(
                    1 + min((distances[i1], distances[i1 + 1], distances_[-1]))
                )
        distances = distances_
    return distances[-1]


def conditioning_check(
    diagrams_per_onset, tokens, ticks_per_quarternote: int = C.TICKS
):
    """Count generated notes that violate the diagram active at their onset."""

    def _search_diagram(onset, diagrams_per_onset):
        """Find the latest diagram whose onset does not exceed ``onset``."""
        onsets = sorted(diagrams_per_onset.keys(), reverse=True)
        if onsets[-1] > onset:
            # no diagram for current notes, everything is allowed
            return "0.0.0.0.0.0"
        for o in onsets:
            if onset >= o:
                return diagrams_per_onset[o]
        return diagrams_per_onset[onsets[0]]

    # now processing the actual prediction
    current_diagram = _search_diagram(0, diagrams_per_onset)
    current_diagram = current_diagram.split(".")
    current_diagram = [1 if v != "x" else 0 for v in current_diagram]
    errors = 0
    num_notes = 0
    ref_onset = 0
    bar_count = 0
    for t in tokens:
        if t == "<bar>":
            bar_count += 1
            ref_onset = ticks_per_quarternote * 4 * (bar_count - 1)
        if "onset" in t:
            o = int(t.split(":")[-1])
            current_diagram = _search_diagram(o + ref_onset, diagrams_per_onset)
            current_diagram = current_diagram.split(".")
            current_diagram = [1 if v != "x" else 0 for v in current_diagram]
        if "string" in t and bar_count >= 2:
            num_notes += 1
            s = int(t.split(":")[-1])
            if current_diagram[6 - s] == 0:
                errors += 1
    return 1 - errors / num_notes if num_notes > 0 else 1
