CREDIT CARD FRAUD DETECTION - STREAMLIT

Isi folder:
- app.py                         : aplikasi Streamlit
- requirements.txt               : daftar library Python
- .streamlit/secrets.toml.example: contoh konfigurasi token Kaggle

1. Buat virtual environment (opsional, tetapi disarankan).
2. Install library:
   pip install -r requirements.txt

3. Konfigurasi token Kaggle:
   - Buka https://www.kaggle.com/settings
   - Buat API token dari bagian API.
   - Buat folder .streamlit jika belum ada.
   - Salin .streamlit/secrets.toml.example menjadi .streamlit/secrets.toml.
   - Isi KAGGLE_API_TOKEN dengan token Kaggle Anda.
   - Jangan membagikan token dan jangan mengunggah secrets.toml ke GitHub.

4. Jalankan:
   streamlit run app.py

Aplikasi mengambil dataset mlg-ulb/creditcardfraud langsung dari KaggleHub.
Jika autentikasi Kaggle tidak tersedia, pilih opsi unggah CSV sebagai alternatif.

Evaluasi:
- Pembagian data stratified 70% training, 15% validation, 15% testing.
- Model terbaik dipilih berdasarkan PR-AUC pada validation.
- Threshold rekomendasi dihitung dengan memaksimalkan F1 pada validation.
- Pengguna dapat mengetik threshold secara langsung (0 sampai 1) melalui input angka.
- Metrik testing dan confusion matrix dihitung ulang sesuai threshold yang dimasukkan.
- Untuk pelaporan penelitian, tetapkan threshold berdasarkan validation sebelum
  melihat hasil testing agar evaluasi tidak bias.
