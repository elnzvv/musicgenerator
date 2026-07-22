"""
CodeAlpha - Task 3: Music Generation with AI
Step 3: Generate new music using the trained LSTM model.

Run prepare_data.py and train.py first.
This loads model_weights.h5 + mapping.pkl, generates a new note sequence,
and converts it into a playable MIDI file (output.mid).
"""

import pickle
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation, BatchNormalization
from music21 import stream, note, chord, instrument

MAPPING_FILE = "mapping.pkl"
WEIGHTS_FILE = "model_weights.h5"
NOTES_FILE = "notes.pkl"
SEQUENCE_LENGTH = 100
NUM_NOTES_TO_GENERATE = 300   # length of the generated piece
OUTPUT_MIDI_FILE = "output.mid"


def build_model(input_shape, n_vocab):
    model = Sequential([
        LSTM(128, input_shape=input_shape, return_sequences=True),
        Dropout(0.3),
        LSTM(128, return_sequences=True),
        Dropout(0.3),
        LSTM(128),
        Dense(128),
        Dropout(0.3),
        BatchNormalization(),
        Dense(n_vocab),
        Activation("softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    return model


def generate_notes(model, network_input, int_to_note, n_vocab):
    start = np.random.randint(0, len(network_input) - 1)
    pattern = list(network_input[start])

    prediction_output = []

    for _ in range(NUM_NOTES_TO_GENERATE):
        input_seq = np.reshape(pattern, (1, len(pattern), 1))
        input_seq = input_seq / float(n_vocab)

        prediction = model.predict(input_seq, verbose=0)
        index = np.argmax(prediction)

        prediction_output.append(int_to_note[index])

        pattern.append(index)
        pattern = pattern[1:]

    return prediction_output


def create_midi(prediction_output):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        if "." in pattern or pattern.isdigit():
            notes_in_chord = pattern.split(".")
            chord_notes = []
            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                chord_notes.append(new_note)
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp=OUTPUT_MIDI_FILE)
    print(f"Saved generated music to {OUTPUT_MIDI_FILE}")


if __name__ == "__main__":
    with open(MAPPING_FILE, "rb") as f:
        mapping = pickle.load(f)
    note_to_int = mapping["note_to_int"]
    n_vocab = mapping["n_vocab"]
    int_to_note = {i: n for n, i in note_to_int.items()}

    with open(NOTES_FILE, "rb") as f:
        notes = pickle.load(f)

    network_input = []
    for i in range(len(notes) - SEQUENCE_LENGTH):
        seq_in = notes[i:i + SEQUENCE_LENGTH]
        network_input.append([note_to_int[n] for n in seq_in])

    model = build_model((SEQUENCE_LENGTH, 1), n_vocab)
    model.load_weights(WEIGHTS_FILE)

    print("Generating new music...")
    prediction_output = generate_notes(model, network_input, int_to_note, n_vocab)

    create_midi(prediction_output)