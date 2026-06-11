# Museum Analytics — Prediksi Pengunjung

Dashboard prediksi pengunjung museum berbasis Machine Learning (Gradient Boosting Regressor).

## Cara Menjalankan

**1. Install library:**
```bash
pip install -r requirements.txt
```

**2. Siapkan dataset CSV** dengan kolom:
| Kolom      | Tipe    | Keterangan                     |
|------------|---------|-------------------------------|
| Tanggal    | date    | Format: YYYY-MM-DD             |
| Hari       | string  | Senin, Selasa, … Minggu        |
| Libur      | int     | 1 = hari libur, 0 = hari biasa |
| StudyTour  | int     | 1 = ada study tour, 0 = tidak  |
| Pengunjung | int     | Jumlah pengunjung aktual       |

**3. Jalankan app:**
```bash
streamlit run app.py
```

Kalau belum ada dataset di folder, kamu bisa upload CSV langsung dari sidebar.

## Model

- **Algoritma:** Gradient Boosting Regressor  
- **Estimators:** 200  
- **Learning rate:** 0.1  
- **Max depth:** 4  
- **Fitur:** Hari (numerik), Libur, StudyTour  
