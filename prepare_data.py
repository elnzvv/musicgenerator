"""
CodeAlpha - Task 3: Music Generation with AI
Step 1: Parse MIDI files into note/chord sequences using music21.

Run this first, before train.py.
It reads every .mid / .midi file in MIDI_DATASET_DIR, extracts notes and
chords, and saves them as a single pickled list in notes.pkl.
"""

import glob
import pickle
from music21 import converter, note, chord

MIDI_DATASET_DIR = "midi_dataset"
OUTPUT_FILE = "notes.pkl"


def get_notes():
    notes = []
    midi_files = glob.glob(f"{MIDI_DATASET_DIR}/*.mid") + glob.glob(f"{MIDI_DATASET_DIR}/*.midi")

    if not midi_files:
        raise FileNotFoundError(
            f"No .mid/.midi files found in '{MIDI_DATASET_DIR}/'. "
            "Download a MIDI dataset and place files there first."
        )

    print(f"Found {len(midi_files)} MIDI files. Parsing...")

    for i, file in enumerate(midi_files):
        print(f"  [{i + 1}/{len(midi_files)}] {file}")
        try:
            midi = converter.parse(file)
        except Exception as e:
            print(f"    Skipped (could not parse): {e}")
            continue

        notes_to_parse = midi.flatten().notes

        for element in notes_to_parse:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                notes.append(".".join(str(n) for n in element.normalOrder))

    return notes


if __name__ == "__main__":
    notes = get_notes()
    print(f"\nExtracted {len(notes)} notes/chords total.")

    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(notes, f)

    print(f"Saved to {OUTPUT_FILE}. Now run train.py")