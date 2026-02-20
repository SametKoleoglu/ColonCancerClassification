import requests
import streamlit as st
import pandas as pd
import altair as alt
from PIL import Image


API_URL = "http://127.0.0.1:8000"


def main() -> None:
    st.set_page_config(page_title="Colon Cancer Classification", layout="wide")
    page = st.sidebar.radio("Sayfa", ["Tahmin", "Proje Hakkinda"], index=0)
    st.markdown(
        """
        <style>
        body {background-color: #0f172a;}
        .main {background: linear-gradient(135deg,#020617 0%,#0f172a 40%,#111827 100%);}
        .block-container {padding-top: 4rem; padding-bottom: 2rem;}
        .card {
            padding: 1.4rem 1.6rem;
            border-radius: 1rem;
            border: 1px solid rgba(148, 163, 184, 0.35);
            background: rgba(15, 23, 42, 0.9);
            box-shadow: 0 18px 45px rgba(15,23,42,0.75);
        }
        .title-text {
            font-size: 2.3rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            background: linear-gradient(90deg,#38bdf8,#a855f7,#f97316);
            -webkit-background-clip: text;
            color: transparent;
        }
        .subtitle-text {
            color: #cbd5f5;
            font-size: 0.98rem;
        }
        .section-title {
            color: #e5e7eb;
            font-weight: 600;
            font-size: 1rem;
            letter-spacing: 0.04em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="title-text">Colon Cancer Classification</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle-text">Kolon kanseri histopatoloji goruntulerini siniflandirmak icin gelistirilmis '
        "derin ogrenme tabanli karar destek arayuzu.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("")

    if page == "Tahmin":
        st.markdown('<div class="section-title">PROJENIN AMACI</div>', unsafe_allow_html=True)
        about_cols = st.columns(3)
        icons = ["🧬", "🧫", "🩺"]
        texts = [
            "Normal kolon dokusu ile patolojik dokulari ayirt ederek erken taniya yardimci olmasi.",
            "Lympho, stroma, tumor gibi farkli histolojik yapilari otomatik olarak siniflandirmasi.",
            "Patologun is yukunu azaltarak tutarli ve tekrarlanabilir karar destegi saglamasi.",
        ]
        for idx, col in enumerate(about_cols):
            with col:
                st.markdown(
                    f"<div style='font-size:2.1rem; margin-bottom:0.4rem;'>{icons[idx]}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"<p class='subtitle-text'>{texts[idx]}</p>", unsafe_allow_html=True)
        st.markdown("")

        col_left, col_right = st.columns([2.0, 2.2])
        uploaded_file = None
        image = None
        df_result = None
        predicted_label_result = None

        with col_left:
            st.subheader("1. Goruntu Yukle")
            uploaded_file = st.file_uploader(
                "Desteklenen formatlar: PNG, JPG, JPEG, TIF",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
            )
            if uploaded_file is not None:
                image = Image.open(uploaded_file).convert("RGB")
                st.success("Goruntu yuklendi. Sag taraftan tahmin alin.")
            else:
                st.info("Bir histopatoloji goruntusu yukleyin.")

        with col_right:
            st.subheader("2. Tahmin Sonucu")
            if uploaded_file is not None:
                if image is not None:
                    st.image(image, caption="Onizleme", width=260)
                status_container = st.empty()
                if st.button("Tahmin Et", use_container_width=True):
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    with st.spinner("Model tahmini hesaplaniyor..."):
                        try:
                            response = requests.post(f"{API_URL}/predict", files=files, timeout=60)
                        except requests.RequestException:
                            st.error("API istegi sirasinda hata olustu.")
                            return
                    if response.status_code != 200:
                        st.error(f"API hatasi: {response.status_code} - {response.text}")
                        return
                    data = response.json()
                    predicted_label = data.get("predicted_label", "")
                    topk = data.get("topk", [])
                    if not topk:
                        st.warning("Herhangi bir tahmin donmedi.")
                        return
                    status_container.success("Tahmin basarili. Asagidaki grafik ve tabloya goz atabilirsiniz.")
                    labels = [item["label"] for item in topk]
                    probs = [item["probability"] * 100 for item in topk]
                    df = pd.DataFrame(
                        {
                            "Sinif": labels,
                            "Olasilik": probs,
                        }
                    )
                    df_display = df.copy()
                    df_display["Olasilik (%)"] = df_display["Olasilik"].map(lambda v: f"{v:.2f}")
                    df_display = df_display[["Sinif", "Olasilik (%)"]]
                    df_result = df_display
                    predicted_label_result = predicted_label
            else:
                st.info("Once bir goruntu yukleyin ve ardından tahmin alin.")

        if df_result is not None and predicted_label_result is not None:
            st.markdown("")
            st.markdown("### Tahmin Detaylari")
            st.markdown(f"**En olasi sinif:** :violet[{predicted_label_result}]")
            chart = (
                alt.Chart(
                    pd.DataFrame(
                        {
                            "Sinif": df_result["Sinif"],
                            "Olasilik": df_result["Olasilik (%)"].str.replace("%", "").astype(float),
                        }
                    )
                )
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("Sinif", sort="-y", title="Sinif"),
                    y=alt.Y("Olasilik", title="Olasilik (%)"),
                    color=alt.Color("Sinif", legend=None),
                    tooltip=["Sinif", alt.Tooltip("Olasilik", format=".2f")],
                )
                .properties(height=260)
            )
            st.altair_chart(chart, use_container_width=True)
            st.dataframe(df_result, use_container_width=True, hide_index=True)
    else:
        st.markdown('<div class="section-title">PROJE HAKKINDA</div>', unsafe_allow_html=True)
        st.markdown(
            """
            Bu arayuz, kolon kanseri histopatoloji goruntulerini siniflandirmak uzere egitilmis
            derin ogrenme modelini (transfer ogrenme tabanli ResNet) FastAPI uzerinden servis eder
            ve Streamlit ile interaktif olarak sunar.

            - **Backend**: `backend/api.py` uzerinden FastAPI REST API
            - **Model**: `src/model.py` ve `src/inference.py` uzerinden yuklenen egitimli kolon kanseri siniflandiricisi
            - **Frontend**: Bu Streamlit uygulamasi (`frontend/streamlit_app.py`)

            Soldaki sayfa menusu uzerinden tekrar *Tahmin* ekranina donebilir,
            farkli goruntulerle modeli interaktif olarak test edebilirsiniz.
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
