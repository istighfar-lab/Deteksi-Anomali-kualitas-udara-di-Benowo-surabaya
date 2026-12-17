# Benowo Air Quality

Dashboard Streamlit untuk melihat dan menganalisis kualitas udara kawasan
Benowo menggunakan implementasi manual Self-Organizing Map (SOM) dan DBSCAN
dengan `scipy.spatial.cKDTree`.

## Menjalankan aplikasi

Jalankan perintah berikut di terminal pada folder `Project_Sebenarnya`:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Workbook `AirQuality_Benowo_xv6vmsv.xlsx` dibuka otomatis menggunakan sheet
2022-2025 jika tersedia. Dataset lain dapat dimuat melalui menu **Data Dataset**
dalam format Excel (`.xlsx` atau `.xls`) maupun CSV. Untuk workbook, pilih satu
atau beberapa sheet.

## Struktur

- `app.py`: antarmuka Streamlit, navigasi dua menu, ringkasan, grafik, dan input
  pengamatan manual.
- `backend.py`: pembacaan dan preprocessing dataset, DBSCAN manual berbasis
  cKDTree, SOM manual, dan evaluasi.
- `assets/`: gambar latar dan referensi tata letak.

SOM dan DBSCAN menggunakan sembilan fitur serta statistik Z-score dari dataset
valid yang sama. Tidak ada pembagian data training/testing. SOM dilatih sekali
per dataset; perubahan parameter DBSCAN hanya menjalankan ulang DBSCAN.
