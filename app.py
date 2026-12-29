
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import tensorflow as tf

from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path


# =====================================================
# 1. KONFIGURASI APLIKASI
# =====================================================

st.set_page_config(
    page_title="Prediksi Harga Cabai Rawit Merah",
    page_icon="",
    layout="wide"
)

W = 10
FOLDER = Path(__file__).parent


# =====================================================
# 2. MEMUAT DATA DAN MODEL
# =====================================================

@st.cache_data
def load_data():
    data = pd.read_csv(FOLDER / "data_bersih.csv")
    data["Tanggal"] = pd.to_datetime(data["Tanggal"])
    data = data.sort_values("Tanggal").reset_index(drop=True)
    return data


@st.cache_resource
def load_models():
    lstm = load_model(
        FOLDER / "model_lstm.h5",
        compile=False
    )

    nn = load_model(
        FOLDER / "model_nn.h5",
        compile=False
    )

    return lstm, nn


@st.cache_data
def load_evaluasi():
    return pd.read_csv(FOLDER / "evaluasi.csv")


@st.cache_data
def load_hasil_uji():
    hasil = pd.read_csv(FOLDER / "hasil_uji.csv")
    hasil["Tanggal"] = pd.to_datetime(hasil["Tanggal"])
    return hasil


@st.cache_data
def load_hasil_rasio():
    path = FOLDER / "hasil_rasio.csv"

    if path.exists():
        return pd.read_csv(path)

    return None


# =====================================================
# 3. MEMUAT SELURUH KOMPONEN
# =====================================================

try:
    data = load_data()
    model_lstm, model_nn = load_models()
    evaluasi = load_evaluasi()
    hasil_uji = load_hasil_uji()
    hasil_rasio = load_hasil_rasio()

except Exception as e:
    st.error(f"Gagal memuat data atau model: {e}")
    st.info(
        "Pastikan file data_bersih.csv, hasil_uji.csv, "
        "evaluasi.csv, model_lstm.h5, dan model_nn.h5 "
        "berada dalam folder yang sama dengan app.py."
    )
    st.stop()


# =====================================================
# 4. PERSIAPAN SCALER
# =====================================================

harga = data["Harga"].values.reshape(-1, 1)

n_train = int(len(harga) * 0.8)

scaler = MinMaxScaler()
scaler.fit(harga[:n_train])


# =====================================================
# 5. FUNGSI PERAMALAN
# =====================================================

def peramalan(model, nama_model, harga_terakhir, jumlah_hari):

    nilai = np.array(harga_terakhir).reshape(-1, 1)

    if len(nilai) != W:
        raise ValueError(f"Masukkan tepat {W} data harga.")

    nilai_scaled = scaler.transform(nilai).ravel()

    hasil_prediksi = []
    urutan = list(nilai_scaled)

    for i in range(jumlah_hari):

        X = np.array(urutan[-W:]).reshape(1, W)

        if nama_model == "LSTM":
            X = X.reshape(1, W, 1)

        pred = model.predict(X, verbose=0)

        pred_scaled = float(pred.ravel()[0])

        pred_asli = scaler.inverse_transform(
            np.array([[pred_scaled]])
        )[0, 0]

        hasil_prediksi.append(pred_asli)

        urutan.append(pred_scaled)

    return hasil_prediksi


# =====================================================
# 6. SIDEBAR
# =====================================================

st.sidebar.title("🌶️ Menu Aplikasi")

menu = st.sidebar.radio(
    "Pilih Halaman",
    [
        "Dashboard",
        "Data Historis",
        "Perbandingan Model",
        "Evaluasi Model",
        "Peramalan"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    """
    **Penelitian**

    Perbandingan Metode Long Short-Term Memory dan Neural Network
    dalam Peramalan Harga Harian Cabai Rawit Merah
    di Kota Pontianak.
    """
)


# =====================================================
# 7. DASHBOARD
# =====================================================

if menu == "Dashboard":

    st.title("🌶️ Dashboard Prediksi Harga Cabai")
    st.write(
        "Aplikasi perbandingan metode LSTM dan Neural Network "
        "dalam peramalan harga cabai rawit merah di Kota Pontianak."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Jumlah Data",
            f"{len(data):,}"
        )

    with col2:
        st.metric(
            "Harga Terakhir",
            f"Rp {data['Harga'].iloc[-1]:,.0f}"
        )

    with col3:
        st.metric(
            "Model Digunakan",
            "2 Model"
        )

    with col4:
        st.metric(
            "Window Size",
            f"{W} Data"
        )

    st.subheader("Tren Harga Cabai Rawit Merah")

    fig = px.line(
        data,
        x="Tanggal",
        y="Harga",
        title="Pergerakan Harga Cabai Rawit Merah",
        labels={
            "Tanggal": "Tanggal",
            "Harga": "Harga (Rp)"
        }
    )

    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Informasi Penelitian")

    st.write(
        """
        Penelitian ini membandingkan dua metode deep learning,
        yaitu Long Short-Term Memory (LSTM) dan Neural Network (NN).

        Kedua model digunakan untuk mempelajari pola harga historis
        dan menghasilkan prediksi harga cabai rawit merah.
        """
    )


# =====================================================
# 8. DATA HISTORIS
# =====================================================

elif menu == "Data Historis":

    st.title("📊 Data Historis Harga Cabai")

    st.write(
        "Menampilkan data harga cabai rawit merah "
        "yang telah melalui tahap preprocessing."
    )

    col1, col2 = st.columns(2)

    with col1:
        tanggal_awal = st.date_input(
            "Tanggal Awal",
            value=data["Tanggal"].min().date()
        )

    with col2:
        tanggal_akhir = st.date_input(
            "Tanggal Akhir",
            value=data["Tanggal"].max().date()
        )

    if tanggal_awal > tanggal_akhir:
        st.error("Tanggal awal tidak boleh melebihi tanggal akhir.")

    else:
        data_filter = data[
            (data["Tanggal"].dt.date >= tanggal_awal)
            &
            (data["Tanggal"].dt.date <= tanggal_akhir)
        ]

        st.metric("Jumlah Data Ditampilkan", len(data_filter))

        fig = px.line(
            data_filter,
            x="Tanggal",
            y="Harga",
            title="Grafik Harga Historis",
            labels={
                "Tanggal": "Tanggal",
                "Harga": "Harga (Rp)"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Tabel Data Historis")

        st.dataframe(
            data_filter,
            use_container_width=True,
            hide_index=True
        )

        csv = data_filter.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Data Historis",
            data=csv,
            file_name="data_historis_cabai.csv",
            mime="text/csv"
        )


# =====================================================
# 9. PERBANDINGAN MODEL
# =====================================================

elif menu == "Perbandingan Model":

    st.title("📈 Perbandingan Model LSTM dan NN")

    st.write(
        "Perbandingan hasil prediksi kedua model "
        "terhadap harga aktual pada data testing."
    )

    pilihan = st.selectbox(
        "Pilih Model",
        ["Kedua Model", "LSTM", "NN"]
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=hasil_uji["Tanggal"],
            y=hasil_uji["Aktual"],
            name="Harga Aktual",
            mode="lines"
        )
    )

    if pilihan in ["Kedua Model", "LSTM"]:
        fig.add_trace(
            go.Scatter(
                x=hasil_uji["Tanggal"],
                y=hasil_uji["LSTM"],
                name="Prediksi LSTM",
                mode="lines"
            )
        )

    if pilihan in ["Kedua Model", "NN"]:
        fig.add_trace(
            go.Scatter(
                x=hasil_uji["Tanggal"],
                y=hasil_uji["NN"],
                name="Prediksi NN",
                mode="lines"
            )
        )

    fig.update_layout(
        title="Aktual vs Prediksi Harga Cabai",
        xaxis_title="Tanggal",
        yaxis_title="Harga (Rp)",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Tabel Hasil Prediksi")

    st.dataframe(
        hasil_uji,
        use_container_width=True,
        hide_index=True
    )

    csv = hasil_uji.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Hasil Prediksi",
        data=csv,
        file_name="hasil_prediksi.csv",
        mime="text/csv"
    )


# =====================================================
# 10. EVALUASI MODEL
# =====================================================

elif menu == "Evaluasi Model":

    st.title("📋 Evaluasi Model")

    st.write(
        "Evaluasi dilakukan menggunakan empat metrik, "
        "yaitu MAE, MSE, RMSE, dan MAPE."
    )

    st.subheader("Hasil Evaluasi Model 80:20")

    st.dataframe(
        evaluasi.round(2),
        use_container_width=True,
        hide_index=True
    )

    metrik_pilihan = st.selectbox(
        "Pilih Metrik Evaluasi",
        ["MAE", "MSE", "RMSE", "MAPE"]
    )

    fig = px.bar(
        evaluasi,
        x="Model",
        y=metrik_pilihan,
        color="Model",
        title=f"Perbandingan {metrik_pilihan}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Nilai MAE, MSE, RMSE, dan MAPE yang lebih rendah "
        "menunjukkan kesalahan prediksi yang lebih kecil."
    )

    st.divider()

    st.subheader("Hasil Pengujian Rasio Training dan Testing")

    if hasil_rasio is not None:

        st.dataframe(
            hasil_rasio.round(2),
            use_container_width=True,
            hide_index=True
        )

        terbaik = hasil_rasio.loc[
            hasil_rasio["MAPE"].idxmin()
        ]

        st.success(
            f"MAPE terendah: {terbaik['MAPE']:.2f}% "
            f"pada model {terbaik['Model']} "
            f"dengan rasio {terbaik['Rasio']}."
        )

    else:
        st.warning("File hasil_rasio.csv belum tersedia.")


# =====================================================
# 11. PERAMALAN HARGA
# =====================================================

elif menu == "Peramalan":

    st.title("🔮 Peramalan Harga Cabai Rawit Merah")

    st.write(
        "Melakukan peramalan berdasarkan 10 catatan "
        "harga terakhir menggunakan model LSTM atau NN."
    )

    st.divider()

    model_pilihan = st.selectbox(
        "Pilih Metode Peramalan",
        ["LSTM", "NN"]
    )

    jumlah_hari = st.slider(
        "Jumlah Hari Peramalan",
        min_value=1,
        max_value=14,
        value=7
    )

    st.subheader("10 Data Harga Terakhir")

    data_terakhir = data.tail(W).copy()

    st.dataframe(
        data_terakhir,
        use_container_width=True,
        hide_index=True
    )

    harga_input = data_terakhir["Harga"].tolist()

    st.caption(
        "Peramalan menggunakan 10 catatan harga terakhir "
        "dari dataset yang telah dibersihkan."
    )

    if st.button("🔮 Mulai Peramalan", type="primary"):

        try:
            if model_pilihan == "LSTM":
                model = model_lstm
            else:
                model = model_nn

            hasil_prediksi = peramalan(
                model,
                model_pilihan,
                harga_input,
                jumlah_hari
            )

            tanggal_terakhir = data["Tanggal"].iloc[-1]

            tanggal_prediksi = pd.bdate_range(
                start=tanggal_terakhir + pd.Timedelta(days=1),
                periods=jumlah_hari
            )

            hasil_forecast = pd.DataFrame({
                "Tanggal": tanggal_prediksi,
                "Prediksi Harga": hasil_prediksi
            })

            st.success("Peramalan berhasil dilakukan!")

            st.subheader("Hasil Peramalan")

            st.dataframe(
                hasil_forecast,
                use_container_width=True,
                hide_index=True
            )

            harga_terakhir = harga_input[-1]
            harga_akhir_prediksi = hasil_prediksi[-1]

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Harga Terakhir Historis",
                    f"Rp {harga_terakhir:,.0f}"
                )

            with col2:
                st.metric(
                    "Prediksi Terakhir",
                    f"Rp {harga_akhir_prediksi:,.0f}",
                    delta=f"Rp {harga_akhir_prediksi - harga_terakhir:,.0f}"
                )

            # Grafik gabungan historis dan prediksi

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=data["Tanggal"].tail(30),
                    y=data["Harga"].tail(30),
                    name="Harga Historis",
                    mode="lines"
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=hasil_forecast["Tanggal"],
                    y=hasil_forecast["Prediksi Harga"],
                    name="Hasil Peramalan",
                    mode="lines+markers"
                )
            )

            fig.update_layout(
                title=f"Peramalan Harga Menggunakan {model_pilihan}",
                xaxis_title="Tanggal",
                yaxis_title="Harga (Rp)",
                hovermode="x unified"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            csv = hasil_forecast.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download Hasil Peramalan",
                data=csv,
                file_name="hasil_peramalan_cabai.csv",
                mime="text/csv"
            )

            st.caption(
                "Tanggal peramalan menggunakan hari kerja "
                "(Senin–Jumat) dan belum memperhitungkan hari libur nasional."
            )

        except Exception as e:
            st.error(f"Terjadi kesalahan saat peramalan: {e}")


# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.caption(
    "Aplikasi Penelitian | Peramalan Harga Harian Cabai Rawit Merah "
    "di Kota Pontianak | Metode LSTM dan Neural Network"
)
