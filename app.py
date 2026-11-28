"""FedGuard: antarmuka Streamlit. Jalankan: streamlit run app.py"""
import altair as alt
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="FedGuard", page_icon="🛡️", layout="wide")

# Isi identitasmu di sini; kosongkan bila tidak ingin ditampilkan
NAMA = "Yeremias Jati Ola"
NIM = "22220020"

TEAL, RED, BLUE, AMBER, GRAY = "#14B8A6", "#F43F5E", "#38BDF8", "#F59E0B", "#64748B"

CSS = """
<style>
.block-container {padding-top: 3.5rem; max-width: 1200px;}
.hero {padding: 28px 32px; border-radius: 18px; margin-bottom: 18px; color: #fff;
  background: linear-gradient(120deg, #0F172A 0%, #134E4A 55%, #0E7490 100%);
  border: 1px solid rgba(45,212,191,.35); box-shadow: 0 10px 30px rgba(13,148,136,.22);}
.hero .title {font-size: 2.5rem; font-weight: 800; line-height: 1.2;}
.hero .sub {color: #CCFBF1; margin-top: 6px;}
.tag {display: inline-block; margin: 14px 8px 0 0; padding: 4px 12px; border-radius: 99px;
  font-size: .8rem; background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.2);}
.chips {display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 16px;}
.chip {padding: 8px 12px; border-radius: 10px; font-size: .85rem;
  background: rgba(20,184,166,.12); border: 1px solid rgba(20,184,166,.5);}
.chip.bad {background: rgba(244,63,94,.14); border-color: #F43F5E;}
.banner {padding: 14px 18px; border-radius: 12px; margin-bottom: 16px; font-weight: 600;
  border-left: 6px solid; background: rgba(127,127,127,.10);}
.cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px; margin-bottom: 20px;}
.card {padding: 16px 18px; border-radius: 14px; background: rgba(127,127,127,.09);
  border: 1px solid rgba(127,127,127,.22); border-top: 4px solid;}
.card .label {font-size: .85rem; opacity: .75;}
.card .value {font-size: 2rem; font-weight: 800;}
.card .note {font-size: .78rem; opacity: .75;}
.gauge {height: 16px; border-radius: 99px; background: rgba(127,127,127,.2);
  overflow: hidden; margin: 8px 0 16px;}
.gauge div {height: 100%; border-radius: 99px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(content):
    """Tampilkan HTML buatan aplikasi. Jangan pernah diisi input pengguna."""
    st.markdown(content, unsafe_allow_html=True)


html('<div class="hero"><div class="title">🛡️ FedGuard Anti-Cheat</div>'
     '<div class="sub">Deteksi cheat game FPS secara kolaboratif antar server, '
     'diuji terhadap serangan poisoning</div>'
     '<span class="tag">🌸 Flower</span>'
     '<span class="tag">🔒 Information Security</span>'
     '<span class="tag">🤝 Federated Learning</span></div>')
if NAMA or NIM:
    st.caption(" · ".join(v for v in (NAMA, NIM) if v))


@st.cache_data(max_entries=40, show_spinner="Melatih model federasi...")
def simulate(**config):
    return core.run_federation(**config)


with st.sidebar:
    st.header("🤝 Federasi")
    n_clients = st.slider("Jumlah server game (klien)", 5, 20, 10)
    rounds = st.slider("Ronde pelatihan", 5, 50, 20)
    local_epochs = st.slider("Epoch lokal", 1, 20, 5)

    limit = core.max_attackers(n_clients)
    st.header("☠️ Serangan")
    attack = st.selectbox("Jenis serangan", core.ATTACKS, index=2)
    n_attackers = st.slider("Server disusupi cheater", 0, limit, min(3, limit))
    scale = st.slider("Kekuatan serangan", 1.0, 10.0, 4.0, 0.5,
                      help="Berlaku untuk sign flipping dan Gaussian noise.")

    st.header("🛡️ Pertahanan")
    method = st.selectbox("Metode agregasi", core.AGGREGATORS)
    tolerated = st.slider("Penyerang yang diantisipasi server", 0, limit,
                          min(3, limit), help="Dipakai Trimmed Mean dan Krum.")
    seed = int(st.number_input("Random seed", 0, 9999, 42))

config = dict(n_clients=n_clients, n_attackers=n_attackers, attack=attack,
              tolerated=tolerated, rounds=rounds, local_epochs=local_epochs,
              scale=scale, seed=seed)
runs = {m: simulate(method=m, **config) for m in core.AGGREGATORS}
history, params = runs[method]
final = history[-1]
under_attack = attack != "Tidak ada" and n_attackers > 0
healthy = final["Akurasi"] >= 0.8

tab_sim, tab_compare, tab_player, tab_about = st.tabs(
    ["📈 Simulasi", "⚔️ Bandingkan Pertahanan", "🎯 Cek Pemain", "ℹ️ Tentang"])

with tab_sim:
    st.subheader("Jaringan server game")
    chips = []
    for i in range(n_clients):
        bad = under_attack and i < n_attackers
        chips.append(f'<div class="chip{" bad" if bad else ""}">'
                     f'{"☠️" if bad else "🎮"} Server {i + 1}</div>')
    html(f'<div class="chips">{"".join(chips)}</div>')

    if healthy:
        color, text = TEAL, ("✅ Model bertahan dari serangan" if under_attack
                             else "✅ Model sehat, tidak ada serangan")
    elif under_attack:
        color, text = RED, "🚨 Model terganggu serangan. Coba metode pertahanan lain."
    else:
        color, text = AMBER, "⚠️ Model belum akurat. Coba tambah ronde pelatihan."
    html(f'<div class="banner" style="border-color:{color}">{method}: {text}</div>')

    names = ["Akurasi", "Recall cheater", "Presisi", "False positive rate"]
    colors = [TEAL, BLUE, AMBER, RED]
    baseline = runs["FedAvg"][0][-1]
    cards = []
    for name, color in zip(names, colors):
        if method == "FedAvg":
            note = ("Lebih rendah lebih baik" if name == "False positive rate"
                    else "Lebih tinggi lebih baik")
        else:
            diff = (final[name] - baseline[name]) * 100
            note = f"{diff:+.1f} poin dibanding FedAvg"
        cards.append(f'<div class="card" style="border-top-color:{color}">'
                     f'<div class="label">{name}</div>'
                     f'<div class="value">{final[name]:.1%}</div>'
                     f'<div class="note">{note}</div></div>')
    html(f'<div class="cards">{"".join(cards)}</div>')

    long = pd.DataFrame(history).melt("Ronde", names, "Metrik", "Nilai")
    chart = alt.Chart(long).mark_line(strokeWidth=3, point=True).encode(
        x=alt.X("Ronde:Q", scale=alt.Scale(domain=[1, rounds])),
        y=alt.Y("Nilai:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        color=alt.Color("Metrik:N", scale=alt.Scale(domain=names, range=colors),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Ronde:Q", "Metrik:N", alt.Tooltip("Nilai:Q", format=".1%")],
    ).properties(height=360)
    st.altair_chart(chart, width="stretch")
    st.caption("Diukur pada 2.000 data pemain sintetis yang tidak dipakai melatih model.")

with tab_compare:
    st.subheader("Akurasi akhir tiap metode")
    st.caption("Data dan serangan sama. Metode yang sedang dipilih diberi warna hijau.")
    scores = pd.DataFrame({"Metode": list(runs),
                           "Akurasi": [h[-1]["Akurasi"] for h, _ in runs.values()]})
    base = alt.Chart(scores).encode(
        y=alt.Y("Metode:N", sort="-x", title=None),
        x=alt.X("Akurasi:Q", title=None, scale=alt.Scale(domain=[0, 1.12]),
                axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1])),
    )
    bars = base.mark_bar(cornerRadiusEnd=6).encode(
        color=alt.condition(alt.datum.Metode == method,
                            alt.value(TEAL), alt.value(GRAY)))
    labels = base.mark_text(align="left", dx=6, color=GRAY, fontSize=14).encode(
        text=alt.Text("Akurasi:Q", format=".1%"))
    st.altair_chart((bars + labels).properties(height=240), width="stretch")

    st.subheader("Perkembangan per ronde")
    trend = pd.DataFrame([{"Metode": m, "Ronde": row["Ronde"], "Akurasi": row["Akurasi"]}
                          for m, (h, _) in runs.items() for row in h])
    lines = alt.Chart(trend).mark_line(strokeWidth=3).encode(
        x=alt.X("Ronde:Q", scale=alt.Scale(domain=[1, rounds])),
        y=alt.Y("Akurasi:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        color=alt.Color("Metode:N",
                        scale=alt.Scale(domain=list(core.AGGREGATORS),
                                        range=[RED, BLUE, AMBER, TEAL]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Metode:N", "Ronde:Q", alt.Tooltip("Akurasi:Q", format=".1%")],
    ).properties(height=320)
    st.altair_chart(lines, width="stretch")

    table = pd.DataFrame({m: h[-1] for m, (h, _) in runs.items()}).T.drop(columns="Ronde")
    st.dataframe(table.style.format("{:.1%}"))


PRESETS = {
    "🙂 Pemain biasa": [22, 18, 260, 250, 1.1, 4, 8, 1.0, 50, 0.4],
    "🏆 Pemain pro": [34, 32, 200, 420, 2.2, 4, 8, 1.0, 68, 0.8],
    "🎯 Aimbot": [58, 60, 120, 850, 3.8, 4, 8, 1.0, 50, 2.0],
    "👁️ Wallhack": [22, 18, 260, 250, 2.7, 24, 40, 1.0, 50, 2.0],
    "⚡ Speedhack": [22, 18, 260, 250, 2.0, 4, 8, 1.5, 50, 2.0],
}


def use_preset(values):
    for i, value in enumerate(values):
        st.session_state[f"stat{i}"] = type_of(i)(value)


def type_of(i):
    return float if core.STATS[i][5] else int


for i, value in enumerate(PRESETS["🙂 Pemain biasa"]):
    st.session_state.setdefault(f"stat{i}", type_of(i)(value))

with tab_player:
    st.subheader("Periksa statistik seorang pemain")
    st.write(f"Dinilai oleh model hasil simulasi **{method}**. "
             "Pilih contoh, lalu geser nilainya.")
    if not healthy:
        st.warning("Model saat ini kurang akurat, jadi hasilnya tidak bisa diandalkan. "
                   "Pilih metode pertahanan lain, misalnya Krum.")
    for column, (label, values) in zip(st.columns(len(PRESETS)), PRESETS.items()):
        column.button(label, on_click=use_preset, args=(values,))

    columns = st.columns(2)
    raw = []
    for i, (name, _, _, low, high, decimals) in enumerate(core.STATS):
        kind = type_of(i)
        step = kind(10 ** -decimals) if decimals else 1
        raw.append(columns[i % 2].slider(name, kind(low), kind(high),
                                         step=step, key=f"stat{i}"))

    x = core.scale_features(raw)
    score = float(core.predict_proba(params, x[None, :])[0])
    if score >= 0.8:
        color, verdict = RED, "🚨 Terindikasi cheat"
    elif score >= 0.4:
        color, verdict = AMBER, "🔎 Perlu ditinjau moderator"
    else:
        color, verdict = TEAL, "✅ Tidak terindikasi cheat"
    html(f'<div class="banner" style="border-color:{color}">{verdict} '
         f'· skor {score:.1%}</div>'
         f'<div class="gauge"><div style="width:{score:.1%};'
         f'background:{color}"></div></div>')
    st.caption("Skor ini bahan pemeriksaan lanjutan, bukan dasar tunggal untuk ban.")
    contrib = pd.DataFrame({"Fitur": core.FEATURES, "Kontribusi": x * params[0]})
    st.write("**Mengapa skornya begitu?** Dibandingkan pemain biasa, merah mendorong "
             "ke cheat dan hijau ke arah normal.")
    why = alt.Chart(contrib).mark_bar(cornerRadiusEnd=5).encode(
        y=alt.Y("Fitur:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("Kontribusi:Q", title="Kontribusi"),
        color=alt.condition(alt.datum.Kontribusi > 0, alt.value(RED), alt.value(TEAL)),
        tooltip=["Fitur:N", alt.Tooltip("Kontribusi:Q", format=".2f")],
    ).properties(height=alt.Step(32))
    st.altair_chart(why, width="stretch")

with tab_about:
    steps = [("1️⃣", "Latih lokal", "Tiap server game melatih model di data pemainnya sendiri."),
             ("2️⃣", "Kirim bobot", "Hanya bobot model yang dikirim, bukan data pemain."),
             ("3️⃣", "Agregasi", "Server menggabungkan bobot dengan fungsi Flower."),
             ("4️⃣", "Ulangi", "Model global dibagikan untuk ronde berikutnya.")]
    html('<div class="cards">' + "".join(
        f'<div class="card" style="border-top-color:{TEAL}"><div class="value">{icon}</div>'
        f'<b>{title}</b><div class="note">{desc}</div></div>'
        for icon, title, desc in steps) + "</div>")
    st.markdown("""
### Model ancaman
| Serangan | Cara kerja |
|---|---|
| Label flipping | Server jahat menandai cheater sebagai pemain bersih dan sebaliknya |
| Sign flipping | Server jahat mengirim pembaruan berlawanan arah dan diperbesar |
| Gaussian noise | Server jahat mengirim bobot acak |

### Pertahanan
**Median** dan **Trimmed Mean** meredam nilai ekstrem per parameter.
**Krum** memilih satu pembaruan yang paling dekat dengan tetangganya.
**FedAvg** adalah pembanding tanpa pertahanan.

### Ambang keputusan
Di tab Cek Pemain: skor di bawah 40% bersih, 40% sampai di bawah 80% ditinjau
moderator, 80% ke atas terindikasi cheat. Metrik simulasi memakai ambang 50%.

### Keterbatasan
- Cheat yang dikenali: aimbot, wallhack, speedhack, triggerbot, no-recoil.
- Porsi cheater dibuat sekitar 50%, jauh di atas kondisi nyata.
- Data sepenuhnya sintetis, sehingga angka tidak mewakili performa dunia nyata.
- Federasi disimulasikan dalam satu proses, bukan lewat jaringan.
- Bobot model masih bisa membocorkan informasi. Pengembangan lanjut:
  secure aggregation dan differential privacy.
""")
