#!/usr/bin/env python3
"""
train_audio_model.py

Complete training script for audio classification using MFCC + 2D CNN.

Usage:
  python train_audio_model.py --data_dir "./Raw Audio" --output model_kecelakaan.h5

This script:
 - Loads .wav files from selected folders under the dataset directory
 - Pads/truncates audio to fixed duration (2.5s)
 - Extracts 40 MFCC coefficients per frame
 - Trains a 2D CNN on MFCC "images"
 - Saves the trained Keras model to an .h5 file and saves class labels

"""
import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import tensorflow as tf
from tensorflow.keras import regularizers


def list_audio_files(root: str, include_dirs: List[str]) -> List[Tuple[str, str]]:
    """Collect (filepath, label) tuples from include_dirs under root.
    Only .wav files are considered.
    """
    root_path = Path(root)
    pairs = []
    for label in include_dirs:
        dirpath = root_path / label
        if not dirpath.exists():
            continue
        for ext in (".wav", ".WAV", ".flac", ".mp3"):
            for p in dirpath.rglob(f"*{ext}"):
                pairs.append((str(p), label))
    return pairs


def load_trim_pad(path: str, sr: int, target_samples: int, augment: bool = False) -> np.ndarray:
    """Load audio and pad/truncate to target_samples length."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    if len(y) < target_samples:
        y = np.pad(y, (0, target_samples - len(y)))
    else:
        y = y[:target_samples]
        
    if augment:
        # Add random white noise
        noise_amp = 0.005 * np.random.uniform() * np.amax(y)
        y = y + noise_amp * np.random.normal(size=y.shape[0])
    return y


def extract_mfcc(y: np.ndarray, sr: int, n_mfcc: int) -> np.ndarray:
    """Return MFCC matrix transposed to shape (frames, n_mfcc)."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    # mfcc shape: (n_mfcc, frames) -> transpose to (frames, n_mfcc)
    return mfcc.T


def build_dataset(pairs: List[Tuple[str, str]], sr: int, duration: float, n_mfcc: int):
    target_samples = int(sr * duration)
    X_list = []
    y_list = []
    for path, label in pairs:
        try:
            # Original
            y = load_trim_pad(path, sr, target_samples, augment=False)
            mf = extract_mfcc(y, sr, n_mfcc=n_mfcc)
            mf = (mf - np.mean(mf)) / (np.std(mf) + 1e-9)
            X_list.append(mf)
            y_list.append(label)
            
            # Augmented
            y_aug = load_trim_pad(path, sr, target_samples, augment=True)
            mf_aug = extract_mfcc(y_aug, sr, n_mfcc=n_mfcc)
            mf_aug = (mf_aug - np.mean(mf_aug)) / (np.std(mf_aug) + 1e-9)
            X_list.append(mf_aug)
            y_list.append(label)
        except Exception as e:
            print(f"Warning: failed to process {path}: {e}")
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)
    # add channel axis for Conv2D
    X = X[..., np.newaxis]
    return X, y


def create_model(input_shape, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(0.001)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(0.001)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(0.001)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def main(args):
    include = [c.strip() for c in args.include_classes.split(',') if c.strip()]
    print(f"Scanning data dir: {args.data_dir}\nInclude classes: {include}")
    pairs = list_audio_files(args.data_dir, include)
    if not pairs:
        raise SystemExit(f"No audio files found under {args.data_dir} for classes {include}")

    print(f"Found {len(pairs)} audio files. Building dataset...")
    X, y = build_dataset(pairs, sr=args.sr, duration=args.duration, n_mfcc=args.n_mfcc)
    print(f"Raw dataset shapes -> X: {X.shape}, y: {y.shape}")

    # Ensure consistent frames across all samples
    frames = X.shape[1]
    print(f"MFCC frames per sample: {frames}, coeffs: {X.shape[2]}")

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    num_classes = len(le.classes_)
    y_cat = tf.keras.utils.to_categorical(y_enc, num_classes=num_classes)

    # Train/Val split
    X_train, X_val, y_train, y_val = train_test_split(X, y_cat, test_size=0.2, random_state=42, stratify=y_enc)
    print(f"Train/Val shapes -> X_train: {X_train.shape}, X_val: {X_val.shape}")

    # Compute class weights
    y_integers = np.argmax(y_train, axis=1)
    class_weights_arr = class_weight.compute_class_weight(class_weight='balanced', classes=np.unique(y_integers), y=y_integers)
    class_weights_dict = {i: weight for i, weight in enumerate(class_weights_arr)}
    print(f"Computed Class Weights: {class_weights_dict}")

    input_shape = (frames, X.shape[2], 1)
    model = create_model(input_shape, num_classes)
    model.summary()

    # Callbacks
    early = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=args.patience, restore_best_weights=True)

    # Train
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[early],
        class_weight=class_weights_dict
    )

    # Save model and classes
    out_model = args.output
    model.save(out_model)
    classes_path = Path(out_model).with_suffix('.classes.json')
    with open(classes_path, 'w') as f:
        json.dump(list(le.classes_), f, indent=2)

    print(f"Saved model to {out_model}")
    print(f"Saved class labels to {classes_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train audio classification model (MFCC + 2D CNN)')
    parser.add_argument('--data_dir', type=str, default='Enhanced audio of accident and crime detection/Enhanced Audio/Enhanced Audio', help='Root folder containing class subfolders')
    parser.add_argument('--include_classes', type=str,
                        default='car_crash,scream,tolong,conversation,engine_idling,road_traffic,rain,wind,thunderstorm,gun_shot',
                        help='Comma-separated list of folders to include as classes')
    parser.add_argument('--sr', type=int, default=22050, help='Sampling rate')
    parser.add_argument('--duration', type=float, default=2.5, help='Target duration in seconds')
    parser.add_argument('--n_mfcc', type=int, default=40, help='Number of MFCC coefficients')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--output', type=str, default='model_kecelakaan.h5', help='Output .h5 model filename')
    args = parser.parse_args()
    main(args)
