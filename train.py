"""
CodeAlpha - Task 3: Music Generation with AI
Step 2: Train an LSTM model on the note sequences extracted by prepare_data.py.

Run prepare_data.py first to generate notes.pkl.
Trained weights are saved to model_weights.h5 after training.
"""

import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint

NOTES_FILE = "notes.pkl"
SEQUENCE_LENGTH = 100
EPOCHS = 40
BATCH_SIZE = 64
WEIGHTS_FILE = "model_weights.h5"
MAPPING_FILE = "mapping.pkl"

print("GPUs available:", tf.config.list_physical_devices('GPU'))


def prepare_sequences(notes, n_vocab):
    pitch_names = sorted(set(notes))
    note_to_int = {note: i for i, note in enumerate(pitch_names)}

    network_input = []
    network_output = []

    for i in range(len(notes) - SEQUENCE_LENGTH):
        seq_in = notes[i:i + SEQUENCE_LENGTH]
        seq_out = notes[i + SEQUENCE_LENGTH]
        network_input.append([note_to_int[n] for n in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)

    X = np.reshape(network_input, (n_patterns, SEQUENCE_LENGTH, 1))
    X = X / float(n_vocab)
    y = tf.keras.utils.to_categorical(network_output, num_classes=n_vocab)

    return X, y, note_to_int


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


if __name__ == "__main__":
    with open(NOTES_FILE, "rb") as f:
        notes = pickle.load(f)

    n_vocab = len(set(notes))
    print(f"Vocabulary size: {n_vocab} unique notes/chords")

    X, y, note_to_int = prepare_sequences(notes, n_vocab)
    print(f"Training on {X.shape[0]} sequences")

    with open(MAPPING_FILE, "wb") as f:
        pickle.dump({"note_to_int": note_to_int, "n_vocab": n_vocab}, f)

    model = build_model((X.shape[1], X.shape[2]), n_vocab)
    model.summary()

    checkpoint = ModelCheckpoint(
        WEIGHTS_FILE, monitor="loss", verbose=1,
        save_best_only=True, mode="min"
    )

    model.fit(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[checkpoint])

    print(f"\nTraining done. Best weights saved to {WEIGHTS_FILE}")
    print("Now run generate.py to create new music.")