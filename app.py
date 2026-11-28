"""FedShield: antarmuka Streamlit. Jalankan: streamlit run app.py"""
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="FedShield", page_icon="🛡️", layout="wide")

st.title("🛡️ FedShield")
st.caption("Deteksi URL phishing kolaboratif dengan Federated Learning (Flower), "
           "lengkap dengan simulasi serangan poisoning dan pertahanannya.")


@st.cache_data(max_entries=40, show_spinner="Melatih model federasi...")
def simulate(**config):
    return core.run_federation(**config)


with st.sidebar:
    st.header("Federasi")
    n_clients = st.slider("Jumlah organisasi (klien)", 5, 20, 10)
    rounds = st.slider("Ronde pelatihan", 5, 50, 20)
    local_epochs = st.slider("Epoch lokal", 1, 20, 5)

    limit = core.max_attackers(n_clients)
    st.header("Serangan")
    attack = st.selectbox("Jenis serangan", core.ATTACKS, index=2)
    n_attackers = st.slider("Klien jahat", 0, limit, min(3, limit))
    scale = st.slider("Kekuatan serangan", 1.0, 10.0, 4.0, 0.5,
                      help="Berlaku untuk sign flipping dan Gaussian noise.")

    st.header("Pertahanan")
    method = st.selectbox("Metode agregasi", core.AGGREGATORS)
    tolerated = st.slider("Penyerang yang diantisipasi server", 0, limit,
                          min(3, limit), help="Dipakai Trimmed Mean dan Krum.")
    seed = int(st.number_input("Random seed", 0, 9999, 42))

config = dict(n_clients=n_clients, n_attackers=n_attackers, attack=attack,
              tolerated=tolerated, rounds=rounds, local_epochs=local_epochs,
              scale=scale, seed=seed)

tab_sim, tab_compare, tab_url, tab_about = st.tabs(
    ["Simulasi", "Bandingkan Pertahanan", "Cek URL", "Tentang"])

history, params = simulate(method=method, **config)

with tab_sim:
    st.subheader(f"Hasil akhir: {method}")
    final = history[-1]
    names = ["Akurasi", "Recall phishing", "Presisi", "False positive rate"]
    for column, name in zip(st.columns(4), names):
        column.metric(name, f"{final[name]:.1%}")
    st.line_chart(pd.DataFrame(history).set_index("Ronde")[names])
    st.caption("Diukur pada 2.000 URL uji sintetis yang tidak dipakai melatih model.")

with tab_compare:
    st.write("Semua metode diuji pada data dan serangan yang sama.")
    runs = {m: simulate(method=m, **config)[0] for m in core.AGGREGATORS}
    st.line_chart(pd.DataFrame(
        {m: [row["Akurasi"] for row in h] for m, h in runs.items()},
        index=pd.Index(range(1, rounds + 1), name="Ronde")))
    table = pd.DataFrame({m: h[-1] for m, h in runs.items()}).T.drop(columns="Ronde")
    st.dataframe(table.style.format("{:.1%}"))

with tab_url:
    st.write(f"URL dinilai oleh model global hasil simulasi **{method}** saat ini. "
             "URL hanya dibaca sebagai teks, tidak pernah dibuka.")
    url = st.text_input("Masukkan URL", max_chars=2048,
                        placeholder="http://bank.login.verify.contoh.top/akun")
    if url:
        try:
            x = core.extract_features(url)
        except ValueError as error:
            st.error(f"URL tidak valid: {error}")
        else:
            score = float(core.predict_proba(params, x[None, :])[0])
            st.metric("Skor phishing", f"{score:.1%}")
            if score >= 0.5:
                st.error("Terindikasi phishing menurut model ini.")
            else:
                st.success("Tidak terindikasi phishing menurut model ini. "
                           "Ini bukan jaminan aman.")
            contrib = pd.DataFrame({"Fitur": core.FEATURES, "Nilai": x,
                                    "Kontribusi": x * params[0]})
            contrib = contrib[contrib["Nilai"] > 0]
            st.write("Pengaruh tiap fitur (positif = mendorong ke phishing):")
            st.dataframe(contrib.sort_values("Kontribusi", ascending=False),
                         hide_index=True)

with tab_about:
    st.markdown("""
### Masalah
Organisasi (bank, kampus, rumah sakit) ingin mendeteksi phishing bersama,
tetapi log URL mereka sensitif.

### Solusi
Tiap klien melatih model di datanya sendiri dan hanya mengirim **bobot model**.
Server menggabungkannya dengan fungsi agregasi **Flower**.

### Model ancaman
| Serangan | Cara kerja |
|---|---|
| Label flipping | Klien jahat membalik label latihnya |
| Sign flipping | Klien jahat mengirim pembaruan berlawanan arah dan diperbesar |
| Gaussian noise | Klien jahat mengirim bobot acak |

### Pertahanan
**Median** dan **Trimmed Mean** meredam nilai ekstrem per parameter.
**Krum** memilih satu pembaruan yang paling dekat dengan tetangganya.
**FedAvg** adalah pembanding tanpa pertahanan.

### Keterbatasan
- Data sepenuhnya sintetis, sehingga angka tidak mewakili performa dunia nyata.
- Federasi disimulasikan dalam satu proses, bukan lewat jaringan.
- Bobot model masih bisa membocorkan informasi. Pengembangan lanjut:
  secure aggregation dan differential privacy.
""")
