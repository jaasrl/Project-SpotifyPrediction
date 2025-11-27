import streamlit as st
import pandas as pd
import joblib

# Cargar modelo y threshold
modelo = joblib.load("modelo_spotify_xgb_calibrado.pkl")
threshold = joblib.load("threshold_mejor_precision.pkl")

st.title("🎵 Predicción de éxito de una canción en Spotify")
st.write("Introduce las características de la canción para estimar si será un **éxito** o no.")

# Formulario de entrada
with st.form("form_cancion"):
    danceability = st.slider("Danceability", 0.0, 1.0, 0.78, 0.01)
    energy       = st.slider("Energy", 0.0, 1.0, 0.82, 0.01)
    loudness     = st.number_input("Loudness (dB)", -60.0, 5.0, -5.3, 0.1)
    speechiness  = st.slider("Speechiness", 0.0, 1.0, 0.05, 0.01)
    acousticness = st.slider("Acousticness", 0.0, 1.0, 0.12, 0.01)
    instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0, 0.01)
    liveness     = st.slider("Liveness", 0.0, 1.0, 0.10, 0.01)
    valence      = st.slider("Valence", 0.0, 1.0, 0.65, 0.01)
    tempo        = st.number_input("Tempo (BPM)", 40.0, 240.0, 120.0, 1.0)
    duration_ms  = st.number_input("Duración (ms)", 30000, 600000, 210000, 1000)
    artist_popularity = st.slider("Popularidad del artista", 0, 100, 85, 1)
    n_markets    = st.number_input("Número de mercados", 1, 200, 85, 1)
    release_year = st.number_input("Año de lanzamiento", 1900, 2100, 2018, 1)

    track_genre = st.selectbox(
        "Género del track",
        ["pop", "rock", "latin", "hip hop", "edm", "indie", "other"]
    )

    isrc_country = st.selectbox(
        "País ISRC",
        ["US", "GB", "MX", "BR", "ES", "FR", "DE", "SE", "NL", "Other"]
    )

    submitted = st.form_submit_button("Predecir éxito")

if submitted:
    # Construir DataFrame con la misma estructura que usaste al entrenar
    ejemplo = {
        "danceability": danceability,
        "energy": energy,
        "loudness": loudness,
        "speechiness": speechiness,
        "acousticness": acousticness,
        "instrumentalness": instrumentalness,
        "liveness": liveness,
        "valence": valence,
        "tempo": tempo,
        "duration_ms": duration_ms,
        "artist_popularity": artist_popularity,
        "n_markets": n_markets,
        "track_genre": track_genre,
        "isrc_country": isrc_country,
        "release_year": release_year,
    }

    df_nuevo = pd.DataFrame([ejemplo])

    # El modelo es el calibrador completo (pipeline + XGBoost)
    proba = modelo.predict_proba(df_nuevo)[:, 1][0]
    pred = int(proba >= threshold)

    st.write(f"🔢 Probabilidad de éxito: **{proba:.3f}**")
    if pred == 1:
        st.success("✅ El modelo predice que la canción **SERÁ un éxito** 🥳")
    else:
        st.error("❌ El modelo predice que la canción **NO será un éxito** (al menos según los datos).")
