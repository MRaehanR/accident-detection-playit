# Sistem Klasifikasi Audio - Deteksi Kecelakaan Kerja

Ringkasan cepat:

- Script utama: `train_audio_model.py`
- Data: `Raw Audio/` (subfolder per kelas)
- Output model: `model_kecelakaan.h5` dan `model_kecelakaan.classes.json`

Quickstart:

1. Buat virtualenv dan install dependency:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Jalankan training (contoh):

```bash
python train_audio_model.py --data_dir "Raw Audio" --output model_kecelakaan.h5
```

3. Konversi ke format TensorFlow.js:

```bash
./convert_tfjs.sh model_kecelakaan.h5 tfjs_model_output
```

Hasil konversi dapat langsung dimuat di PWA dengan `tf.loadLayersModel('path/to/tfjs_model_output/model.json')`.

Catatan:
- Pastikan folder dataset berisi subfolder untuk kelas yang ingin dimasukkan (lihat default `include_classes` di skrip).
- Durasi target audio: 2.5 detik (padding/truncating otomatis).
