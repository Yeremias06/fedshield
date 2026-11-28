# 🛡️ FedGuard Anti-Cheat

Deteksi cheat game FPS kolaboratif dengan **Federated Learning (Flower)** dan
**Streamlit**. Peminatan: Information Security.

## Fitur
- Simulasi 5-20 server game dengan data non-IID
- Serangan: label flipping, sign flipping, Gaussian noise
- Pertahanan: FedAvg (pembanding), Median, Trimmed Mean, Krum
- Pemeriksa statistik pemain dengan penjelasan kontribusi fitur

## Jalankan lokal (Python 3.11+)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tes
```bash
pip install pytest
python -m pytest -q
```

## Deploy ke Streamlit Community Cloud
1. Buka https://share.streamlit.io, masuk dengan GitHub.
2. **Create app** → pilih repo, branch `main`, file `app.py`.
3. **Advanced settings** → Python 3.12 → **Deploy**.

## Arsitektur
| File | Isi |
|---|---|
| `core.py` | Fitur pemain, data sintetis, pelatihan lokal, agregasi Flower |
| `app.py` | Antarmuka Streamlit |

Aplikasi memakai fungsi agregasi dari paket `flwr` dalam satu proses. Aplikasi
**tidak** memakai Simulation Engine atau SuperLink/SuperNode Flower.

## Keterbatasan
Data sintetis dan ditujukan untuk pembelajaran. Jangan dipakai sebagai alat
keamanan produksi. Federated learning saja tidak menjamin privasi.
