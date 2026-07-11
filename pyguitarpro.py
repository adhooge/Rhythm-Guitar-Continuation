import pathlib

import guitarpro
import guitarpro as gp
from guitarpro.models import (
    Beat,
    Duration,
    Measure,
    MeasureHeader,
    Note,
    NoteType,
    TimeSignature,
)

import config as C

TICKS_PER_QUARTERNOTE = C.TICKS


def get_diagrams_from_metadata(
    metadata,
    ticks_per_quarternote,
    diagrams=None,
    labels=None,
    diag_per_onset=None,
):
    """Build Guitar Pro chord diagrams indexed by onset in beats.

    ``diag_per_onset`` supplies diagrams aligned with metadata onsets;
    optional ``diagrams`` and ``labels`` override their display values.
    """
    diagrams_per_onset = diag_per_onset
    gpdiagrams_per_onset = {}
    onsets = list(diagrams_per_onset.keys())
    onsets.append(4 * 4 * ticks_per_quarternote)
    diags = list(diagrams_per_onset.values())
    for i in range(len(diags)):
        duration = onsets[i + 1] - onsets[i]
        if diagrams is not None:
            fret_positions = diagrams[i].split(".")
        else:
            fret_positions = diags[i].split(".")
        fret_positions = [int(f) if f != "x" else -1 for f in fret_positions]
        non_zero_frets = [f for f in fret_positions if f != 0]
        chord_diagram = gp.models.Chord(
            length=int(duration * Duration.quarterTime),
            name=f"Chord {i}" if labels is None else labels[i],
            firstFret=(
                0
                if ((non_zero_frets is None) or max(non_zero_frets) < 5)
                else min(non_zero_frets)
            ),
            strings=fret_positions[::-1],
            show=True,
        )
        onset = onsets[i]
        gpdiagrams_per_onset[onset / ticks_per_quarternote] = chord_diagram
    return gpdiagrams_per_onset


def generate_gp5_from_tokens(
    token_sequence,
    filename="output.gp5",
    ticks_per_quarternote=TICKS_PER_QUARTERNOTE,
    diagrams=None,
    labels=None,
    with_frets: bool = False,
    meta=None,
    diag_per_onset=None,
):
    """Render a token sequence as a four-bar, single-track Guitar Pro file."""

    def _get_current_diagram(onset, measure_number, diagrams):
        """Return the diagram active at an absolute beat position."""
        actual_onset = onset + measure_number * C.NUM_BEATS
        diag_onsets = sorted(diagrams.keys(), reverse=True)
        if diag_onsets[-1] > actual_onset:
            return None, None
        for o in diag_onsets:
            if actual_onset >= o:
                return diagrams[o], o
        return diagrams[diag_onsets[-1]], diag_onsets[-1]

    blankgp5 = guitarpro.parse("/home/alexandre/PhD/myMinGPT/blank1track.gp5")
    blankgp5.title = pathlib.Path(filename).stem
    for t, track in enumerate(blankgp5.tracks):
        track.measures = []

    header = MeasureHeader()
    header.start = 0
    header.timeSignature = TimeSignature(numerator=4, denominator=Duration(value=4))
    measure_header = MeasureHeader()
    measure_header.timeSignature = TimeSignature()
    measure_header.timeSignature.numerator = 4
    measure_header.timeSignature.denominator.value = 4
    blankgp5.addMeasureHeader(measure_header)

    track = blankgp5.tracks[0]

    current_measure = Measure(track, header)
    current_measure.start = 0
    voice = current_measure.voices[0]
    start = True
    onset_to_beat_map = {}  # Map absolute onsets to Guitar Pro beats.

    diagrams = get_diagrams_from_metadata(
        meta,
        ticks_per_quarternote,
        diagrams,
        labels,
        diag_per_onset=diag_per_onset,
    )
    token_sequence = token_sequence[token_sequence.index("<start>") :]
    measure_number = 0
    current_diagram = list(diagrams.values())[0]
    next_measure = None
    next_onset_to_beat_map = None
    already_used_diagrams = []
    for i in range(len(token_sequence)):
        token = token_sequence[i]
        if token == "<start>":
            continue  # Ignore start token

        elif token == "<bar>" and not start:
            # Start a new bar
            measure_number += 1
            # add beginning rest if prompt should not start on first beat (previous bar ends with a tied note)
            if 0 not in onset_to_beat_map.keys():
                beat = Beat(voice)
                onsets = list(onset_to_beat_map.keys())
                beat.duration = Duration.fromTime(int(onsets[0] * Duration.quarterTime))
                current_measure.voices[0].beats.insert(
                    0, beat
                )  # Add to the first voice
            track.measures.append(current_measure)
            current_measure = (
                Measure(track, header) if next_measure is None else next_measure
            )
            voice = current_measure.voices[0]
            onset_to_beat_map = (
                {} if next_onset_to_beat_map is None else next_onset_to_beat_map
            )  # Reset for each bar
            next_measure = None
            next_onset_to_beat_map = None

        elif token.startswith("onset:"):
            start = False
            # Parse onset, duration, and string
            onset = float(token.split(":")[1]) / ticks_per_quarternote
            duration_token = token_sequence[i + 1]
            duration_value = float(duration_token.split(":")[1]) / ticks_per_quarternote
            string_token = token_sequence[i + 2]
            string_value = (
                int(string_token.split(":")[1]) if ":" in string_token else "rest"
            )

            measure_remaining_time = 4 - onset

            # check if note should be split into 2 tied notes
            if duration_value > measure_remaining_time:
                # go until barline and put remaining duration afterwards
                first_duration = measure_remaining_time
                second_duration = duration_value - first_duration
            else:
                first_duration = duration_value
                second_duration = None

            # Create or find the corresponding beat for this onset
            if onset not in onset_to_beat_map:
                beat = Beat(voice)
                current_diagram, offset = _get_current_diagram(
                    onset, measure_number, diagrams
                )
                beat.duration = Duration.fromTime(
                    int(first_duration * Duration.quarterTime)
                )
                current_measure.voices[0].beats.append(beat)  # Add to the first voice
                onset_to_beat_map[onset] = beat
                if (current_diagram, offset) not in already_used_diagrams:
                    beat.effect.chord = current_diagram
                    already_used_diagrams.append((current_diagram, offset))
            else:
                beat = onset_to_beat_map[onset]
                current_duration = int(first_duration * Duration.quarterTime)
                if current_duration < beat.duration.time:
                    # too complicated to have several voices for now,
                    # just reducing beat duration to match the shortest note
                    beat.duration = Duration.fromTime(current_duration)

            # Create a note on the specified string (default fret 0)
            if string_value != "rest":
                note = Note(beat)
                note.string = string_value
                if with_frets:
                    fret = current_diagram.strings[string_value - 1]
                    note.value = fret if fret != -1 else 24
                    note.type = guitarpro.NoteType(NoteType.normal)
                else:
                    note.value = 0
                    note.type = guitarpro.NoteType(NoteType.dead)
                beat.notes.append(note)
                beat.status = guitarpro.BeatStatus.normal
            else:
                beat.status = guitarpro.BeatStatus.rest

            # finish tied note if necessary
            if second_duration is not None:
                if next_measure is None:
                    next_measure = Measure(track, header)
                if next_onset_to_beat_map is None:
                    next_onset_to_beat_map = {}
                try:
                    beat = next_onset_to_beat_map[0]
                except KeyError:
                    beat = Beat(next_measure.voices[0])
                    beat.duration = Duration.fromTime(
                        int(second_duration * Duration.quarterTime)
                    )
                    next_measure.voices[0].beats.append(beat)
                    next_onset_to_beat_map[0] = beat
                if string_value != "rest":
                    note = Note(beat)
                    note.string = string_value
                    if with_frets:
                        fret = current_diagram.strings[string_value - 1]
                        note.value = fret if fret != -1 else 24
                        note.type = guitarpro.NoteType(NoteType.tie)
                    else:
                        note.value = 0
                        note.type = guitarpro.NoteType(NoteType.tie)
                    beat.notes.append(note)
                    beat.status = guitarpro.BeatStatus.normal

        elif token == "<end>":
            # Stop parsing when the end token is found
            track.measures.append(current_measure)
            break

    # Save the generated song to a .gp5 file
    guitarpro.write(blankgp5, filename)
    print(f"GP5 file saved as {filename}")


# Example token sequence from the user
token_sequence = [
    "<start>",
    "<bar>",
    "onset:0.0",
    "duration:1.0",
    "string:2",
    "onset:0.0",
    "duration:1.0",
    "string:6",
    "onset:1.0",
    "duration:1.0",
    "string:2",
    "onset:1.0",
    "duration:1.0",
    "string:5",
    "onset:2.0",
    "duration:1.0",
    "string:4",
    "onset:2.0",
    "duration:0.5",
    "string:1",
    "onset:2.5",
    "duration:1.0",
    "string:1",
    "onset:3.0",
    "duration:1.0",
    "string:4",
    "onset:3.5",
    "duration:0.5",
    "string:1",
    "onset:3.5",
    "duration:0.5",
    "string:2",
    "<bar>",
    "onset:0.0",
    "duration:1.0",
    "string:2",
    "onset:0.0",
    "duration:1.0",
    "string:5",
    "onset:1.0",
    "duration:1.0",
    "string:2",
    "onset:1.0",
    "duration:1.0",
    "string:4",
    "onset:2.0",
    "duration:1.0",
    "string:2",
    "onset:2.0",
    "duration:1.0",
    "string:6",
    "onset:3.0",
    "duration:1.0",
    "string:2",
    "onset:3.0",
    "duration:1.0",
    "string:4",
    "<bar>",
    "onset:0.0",
    "duration:1.0",
    "string:2",
    "onset:0.0",
    "duration:1.0",
    "string:5",
    "onset:1.0",
    "duration:1.0",
    "string:2",
    "onset:1.0",
    "duration:1.0",
    "string:4",
    "onset:2.0",
    "duration:1.0",
    "string:2",
    "onset:2.0",
    "duration:1.0",
    "string:6",
    "onset:3.0",
    "duration:1.0",
    "string:2",
    "onset:3.0",
    "duration:1.0",
    "string:4",
    "<end>",
]

# Generate the GP5 file from the provided token sequence
# generate_gp5_from_tokens(token_sequence, 'output.gp5')
