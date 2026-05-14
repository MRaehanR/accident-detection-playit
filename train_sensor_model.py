#!/usr/bin/env python3
import os
import argparse
import json
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf

def read_sensor(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    data = []
    for line in lines:
        if line.startswith('#') or line.startswith('@') or not line.strip(): 
            continue
        parts = line.strip().split(',')
        if len(parts) == 4:
            data.append([float(p) for p in parts])
    return np.array(data)

def generate_windows(acc_data, gyro_data, window_size=128, hop_size=64):
    """
    Interpolate gyro to acc timestamps and extract windows.
    Returns array of windows [window_count, window_size, 6]
    """
    acc_t = acc_data[:, 0]
    gyro_t = gyro_data[:, 0]
    
    # Interpolate gyro (x, y, z) to acc timestamps
    gyro_x_interp = np.interp(acc_t, gyro_t, gyro_data[:, 1])
    gyro_y_interp = np.interp(acc_t, gyro_t, gyro_data[:, 2])
    gyro_z_interp = np.interp(acc_t, gyro_t, gyro_data[:, 3])
    
    # Combine (AccX, AccY, AccZ, GyroX, GyroY, GyroZ)
    combined = np.column_stack((acc_data[:, 1:], gyro_x_interp, gyro_y_interp, gyro_z_interp))
    
    windows = []
    for start in range(0, len(combined) - window_size + 1, hop_size):
        windows.append(combined[start:start+window_size])
        
    return windows

def build_dataset(root_dir, window_size=128):
    root_path = Path(root_dir)
    X_list = []
    y_list = []
    
    # Find all acc files
    acc_files = list(root_path.rglob("*_acc_*.txt"))
    for acc_file in acc_files:
        # Try to find corresponding gyro file
        gyro_file = Path(str(acc_file).replace('_acc_', '_gyro_'))
        
        if gyro_file.exists():
            try:
                acc_data = read_sensor(acc_file)
                gyro_data = read_sensor(gyro_file)
                
                if len(acc_data) < window_size or len(gyro_data) < 2:
                    continue
                    
                # Determine label: FALLS vs ADL
                parts = acc_file.parts
                if "FALLS" in parts:
                    label = "Kecelakaan/Jatuh"
                else:
                    label = "Normal"
                    
                windows = generate_windows(acc_data, gyro_data, window_size, window_size//2)
                for w in windows:
                    X_list.append(w)
                    y_list.append(label)
                    
            except Exception as e:
                print(f"Failed to process {acc_file}: {e}")
                
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)
    return X, y

def create_model(input_shape, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(batch_input_shape=(None,) + input_shape),
        tf.keras.layers.Conv1D(filters=64, kernel_size=3, activation='relu'),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Conv1D(filters=128, kernel_size=3, activation='relu'),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def main(args):
    print(f"Scanning data dir: {args.data_dir}")
    X, y = build_dataset(args.data_dir, window_size=args.window_size)
    if len(X) == 0:
        raise SystemExit("No valid data found. Check the dataset path.")
        
    print(f"Dataset extracted: {X.shape[0]} windows. Shape: {X.shape}")
    
    # Standard scaler over the whole dataset
    mean = np.mean(X, axis=(0,1), keepdims=True)
    std = np.std(X, axis=(0,1), keepdims=True)
    X = (X - mean) / (std + 1e-9)
    
    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    num_classes = len(le.classes_)
    y_cat = tf.keras.utils.to_categorical(y_enc, num_classes=num_classes)

    X_train, X_val, y_train, y_val = train_test_split(X, y_cat, test_size=0.2, random_state=42, stratify=y_enc)
    print(f"Train/Val shapes -> X_train: {X_train.shape}, X_val: {X_val.shape}")

    input_shape = (args.window_size, 6)
    model = create_model(input_shape, num_classes)
    model.summary()

    early = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=args.patience, restore_best_weights=True)

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[early]
    )

    out_model = args.output
    model.save(out_model)
    classes_path = Path(out_model).with_suffix('.classes.json')
    scaler_path = Path(out_model).with_name(Path(out_model).stem + ".scaler.json")
    
    with open(classes_path, 'w') as f:
        json.dump(list(le.classes_), f, indent=2)
        
    with open(scaler_path, 'w') as f:
        json.dump({
            "mean": mean.flatten().tolist(),
            "std": std.flatten().tolist()
        }, f, indent=2)

    print(f"Saved model to {out_model}")
    print(f"Saved class labels to {classes_path}")
    print(f"Saved scaler params to {scaler_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='MobiFall_Dataset_v2.0')
    parser.add_argument('--window_size', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--output', type=str, default='model_sensor.h5')
    args = parser.parse_args()
    main(args)