## Plan: Sistem Klasifikasi Audio Kecelakaan Kerja (Model Training)

Sistem ini dirancang untuk mendeteksi suara kecelakaan atau kondisi darurat di lingkungan kerja dari dataset audio menggunakan ekstraksi fitur MFCC dan arsitektur 2D Convolutional Neural Network (CNN). Model akhirnya akan dideploy ke PWA menggunakan TensorFlow.js. Format plan ini disusun agar *AI agent* berikutnya dapat langsung dan mudah mengimplementasikan kode.

**Context & Root Directory**
- Root Directory: `/Users/raehan/Projects/playit/`
- Target Dataset Path: `/Users/raehan/Projects/playit/Raw Audio/`

**Technical Specifications**
- Audio Sample Rate (sr): `22050` Hz (default librosa)
- Target Duration: `2.5` seconds -> `55125` numpy array samples
- Number of MFCCs: `40`
- Model Input Shape: `(num_frames, 40, 1)`

**Dependencies Requirement**
- `numpy`, `librosa`, `scikit-learn`, `tensorflow`, `tensorflowjs`

**Steps**
1. **Data Preprocessing & Loading (`train_audio_model.py`)**:
   - *Filter Data*: Iterasi direktori dataset.
     - **Include Classes**: `car_crash`, `scream`, `tolong`, `conversation`, `engine_idling`, `road_traffic`, `rain`, `wind`, `thunderstorm`, `gun_shot`.
     - **Exclude Classes**: `jambret`, `maling`, `rampok`, `.txt` files.
   - *Feature Extraction*: Load audo dengan `librosa.load(sr=22050)`. Lakukan *zero-padding* `np.pad` (jika durasi < 2.5s) atau *truncating* array (jika > 2.5s) agar panjang sampel sama (55125 samples). Ekstrak nilai fitur **MFCC**: `librosa.feature.mfcc(y=audio, sr=22050, n_mfcc=40)`.
   - *Reshape*: Ubah dimensi array (tambahan channel-axis) menjadi `(samples, num_frames, 40, 1)` agar diakomodir oleh iterasi filter spasial 2D CNN.
2. **Data Splitting & Encoding (`train_audio_model.py`)**:
   - Representasikan nama *class* ke skalar dengan `LabelEncoder` dari `sklearn.preprocessing`.
   - Ubah vektor menjadi tensor one-hot encoding menggunakan `tensorflow.keras.utils.to_categorical`.
   - Gunakan fungsi split `train_test_split` untuk membagi subset (**80% Train, 20% Validation**).
3. **Model Architecture (`train_audio_model.py`)**:
   - Tipe model Sequential.
   - Layer blok pertama: `Conv2D` (misal 32 filters, ukuran kernel 3x3), aktivasi `relu`, diikuti `MaxPooling2D`.
   - Layer blok kedua: `Conv2D` (misal 64 filters, kernel 3x3), `relu`, `MaxPooling2D`, regulariasi `Dropout(0.3)`.
   - `Flatten()` layer.
   - `Dense()` classifer layer (128 units, `relu`), dan `Dropout(0.3)`.
   - `Dense()` Output layer unit parameter sama dengan nilai `num_classes` serta aktivasi `softmax`.
   - Kompilasi Model: `optimizer='adam'`, `loss='categorical_crossentropy'`, `metrics=['accuracy']`.
4. **Model Training (`train_audio_model.py`)**:
   - Deklarasikan implementasi `EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)`.
   - Jalankan `model.fit()` menyesuaikan subset dengan `batch_size=32`, estimasi `epochs=50`, sematkan callback awal.
5. **Export Model (`train_audio_model.py`)**:
   - Ekspor bobot hdf5 dengan `model.save('model_kecelakaan.h5')`.
6. **TFJS Conversion (`convert_tfjs.sh`)**:
   - Buat script utilitas konversi berisi string perintah: `tensorflowjs_converter --input_format keras model_kecelakaan.h5 tfjs_model_output/`

**Relevant files**
- `/Users/raehan/Projects/playit/train_audio_model.py` — Script utama.
- `/Users/raehan/Projects/playit/convert_tfjs.sh` — Bash script target konversi ke web-based.
- `/Users/raehan/Projects/playit/requirements.txt` — Modul pendefinisan *third-party pip dependencies*.

**Verification**
1. Penjalanan preprocessing harus me-return struktur matriks list X:`(N, frames, 40, 1)`, dan Y:`(N, num_classes)`.
2. Python execution sukses membangun topologi Network melalui `.summary()`, serta progress bar jalan tanpa memblokir error Out-Of-Memory (OOM).
3. Terproduksinya output model `model_kecelakaan.h5`.
4. Run utilitas terminal `bash convert_tfjs.sh` dan memverifikasi folder model TensorFlow.js yang memuat metadata `model.json` dan shard pecahan `group1-shard1of1.bin` siap digunakan disisi Frontend PWA.

**Decisions**
- Class *Background* / aktivitas normal dimasukkan hanya supaya threshold prediksi tidak bias *False Positive*.
- Operasi di-handle semuanya secara statik fix dimensional array dibanding *sequence-based* RNN demi menekan ukuran package library deployment dan performa respons time deteksi di client-side PWA.