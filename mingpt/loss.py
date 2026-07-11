"""Loss functions for diagram-aware sequence generation."""

import torch
import torch.nn.functional as F

ONSET0 = 107
ONSET47 = 154
BAR = 9
END = 8


def softargmax1d(input, beta=100):
    """Approximate argmax positions along the final tensor dimension."""
    *_, n = input.shape
    input = F.softmax(beta * input, dim=-1)
    indices = torch.linspace(0, 1, n, device=input.device)
    result = torch.sum((n - 1) * input * indices, dim=-1)
    return result


def _make_array_played_strings(onsets, strings):
    """Place predicted string events into a bar-by-eighth-note indicator array."""
    num_notes = len(onsets)
    out = torch.zeros(
        (8 * 4, 6), device=onsets.device
    )  # eighth note resolution,
    # no prediction on first bar
    current_bar = 1
    previous_onset = None
    for i in range(num_notes):
        onset = int(onsets[i].item()) - ONSET0
        if previous_onset is not None and onset < previous_onset:
            # it should mean that we switched to a new BAR
            current_bar += 1
        string = 6 - int(strings[i].item())
        if string != 0:
            # only process if it's not a rest
            out[(current_bar * 8) + (onset // 6), string - 1] = 1
    return out


def diagram_loss(logits, diagrams, targets, padding_value):
    """Penalize generated notes played on strings absent from their diagrams."""
    total_loss = 0
    batch_size = logits.shape[0]
    diagrams = diagrams.view((-1, 8 * 4, 7))
    for b in range(batch_size):
        start_prediction = (
            (targets[b] == -1).nonzero(as_tuple=True)[0][-1].item()
        )
        tokens = softargmax1d(logits[b])
        try:
            end = (tokens == END).nonzero(as_tuple=True)[0][0].item()
            # set everything to -1 after first <end> token and before start of pred
        except IndexError:
            # there is no end token, just stop when targets stop
            end = (
                (targets[b] == padding_value)
                .nonzero(as_tuple=True)[0][0]
                .item()
            )
        tokens[end:] = -1
        tokens[: start_prediction + 1] = -1
        authorized_strings = diagrams[
            b, :, :6
        ]  # drop last col that shows new diag
        penalty_mask = authorized_strings - 1  # change 1 to 0 and 0 to -1
        onsets = tokens[ONSET0 <= tokens]
        onsets = onsets[ONSET47 >= onsets]
        strings = tokens[0 <= tokens]
        strings = strings[6 >= strings]
        if onsets.shape != strings.shape:
            # can happen when the model fails at respecting the sequence format
            # Just penalize it and move on
            max_errors = max(len(onsets), len(strings))
            total_loss += max_errors
            continue
        played_strings = _make_array_played_strings(onsets, strings)
        penalty = penalty_mask * played_strings
        total_loss += torch.abs(torch.sum(penalty)).item()
    return total_loss / batch_size  # average over batch to limit impact
