# MusicGenerationAI

An AI system that generates original piano music by learning patterns from classical MIDI compositions, using a Recurrent Neural Network (LSTM).

## Overview

This project explores generative AI in the music domain. Instead of following pre-programmed rules, the model learns the "grammar" of music directly from real classical piano pieces — studying how notes and chords follow one another — and then uses that knowledge to generate a completely new, original sequence of music.

## How it works

1. **Data preparation** (`prepare_data.py`) — parses a folder of classical piano MIDI files and extracts every note and chord into a clean, structured sequence using `music21`.
2. **Training** (`train.py`) — builds an LSTM-based neural network and trains it to predict the next note given the previous 100 notes. The model gradually improves over many training epochs, tracked by a decreasing loss value.
3. **Generation** (`generate.py`) — loads the trained model and generates a brand new sequence of notes, one prediction at a time, starting from a random seed. The result is converted back into a playable `.mid` file.

## Tech Stack

- **Python**
- **music21** — MIDI parsing and music21-to-note-sequence conversion
- **TensorFlow / Keras** — building and training the neural network
- **LSTM (Long Short-Term Memory)** — a recurrent neural network architecture well-suited for sequential data like music, since it can retain information from earlier notes when predicting what comes next
- **NumPy** — data reshaping and numerical processing

## Setup

```bash
pip install -r requirements.txt
```

1. Download a MIDI dataset (e.g. [Classical Music MIDI on Kaggle](https://www.kaggle.com/datasets/soumikrakshit/classical-music-midi))
2. Place `.mid` files inside the `midi_dataset/` folder
3. Run the pipeline in order:

```bash
python prepare_data.py   # parses MIDI files -> notes.pkl
python train.py          # trains the LSTM model -> model_weights.h5
python generate.py       # generates new music -> output.mid
```

4. Open `output.mid` with any media player that supports MIDI (e.g. VLC), or drag and drop it into an online player such as [onlinesequencer.net/import](https://onlinesequencer.net/import).

## Note on model size and training time

This project was trained on a relatively small dataset (10 MIDI files) with a lightweight model configuration (2 LSTM layers, 128 units, 30 epochs) to keep training time reasonable on a standard CPU. As a result, the generated music is fairly simple and can sound repetitive.

If you have access to a more powerful CPU/GPU, you can get noticeably better, more musical results by adjusting the parameters in `train.py` (make sure to mirror any architecture changes in `generate.py`'s `build_model` function as well, since the two must match to load the saved weights):

- **More/larger MIDI files** in `midi_dataset/` — more training data generally improves quality
- **`EPOCHS`** — increase from 30 towards 100+ for more thorough training
- **LSTM layers/units** — increase the number of LSTM layers and/or units per layer (e.g. back to 512) for a more expressive model
- **`SEQUENCE_LENGTH`** — a longer input sequence lets the model consider more musical context per prediction

Keep in mind that increasing these values significantly increases training time, especially without GPU acceleration (native Windows does not support GPU training on TensorFlow >= 2.11 — WSL2 or the TensorFlow-DirectML plugin would be required for that).

## Project Structure

```
CodeAlpha_MusicGenerationAI/
├── midi_dataset/       # input MIDI files (not included, download separately)
├── prepare_data.py     # Step 1: MIDI -> note sequences
├── train.py             # Step 2: train the LSTM model
├── generate.py           # Step 3: generate new music
├── requirements.txt
└── README.md
```
