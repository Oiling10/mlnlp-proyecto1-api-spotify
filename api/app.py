from flask import Flask, request, render_template_string
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# =========================
# Cargar modelos
# =========================
xgb_model = joblib.load("../models/xgb_final.pkl")
lgb_model = joblib.load("../models/lgb_final.pkl")

# =========================
# Cargar objetos de preprocesamiento
# =========================
genre_mean = joblib.load("../models/genre_mean.pkl")
genre_std = joblib.load("../models/genre_std.pkl")
genre_rank = joblib.load("../models/genre_rank.pkl")
artist_mean = joblib.load("../models/artist_mean.pkl")
artist_count = joblib.load("../models/artist_count.pkl")
global_mean = joblib.load("../models/global_mean.pkl")
model_columns = joblib.load("../models/model_columns.pkl")

# =========================
# Cargar datos del proyecto
# =========================
data_train = pd.read_csv("../data/dataTrain_Spotify.csv")
data_test = pd.read_csv("../data/dataTest_Spotify.csv", index_col=0)

data_full = pd.concat(
    [
        data_train.drop(columns=["popularity"], errors="ignore"),
        data_test
    ],
    ignore_index=True
)


def pretratamiento_api(df):
    df = df.copy()

    df["album_name"] = df["album_name"].fillna("unknown")
    df["track_name"] = df["track_name"].fillna("unknown")
    df["artists"] = df["artists"].fillna("unknown")

    df["log_duration"] = np.log1p(df["duration_ms"])
    df["log_speechiness"] = np.log1p(df["speechiness"])
    df["log_acousticness"] = np.log1p(df["acousticness"])
    df["log_instrumentalness"] = np.log1p(df["instrumentalness"])
    df["log_liveness"] = np.log1p(df["liveness"])

    df["is_instrumental"] = (df["instrumentalness"] > 0.5).astype(int)
    df["is_acoustic"] = (df["acousticness"] > 0.5).astype(int)
    df["is_live"] = (df["liveness"] > 0.8).astype(int)
    df["explicit_int"] = df["explicit"].astype(int)

    df["energy_acousticness_ratio"] = df["energy"] / (df["acousticness"] + 1e-6)
    df["loud_energy_ratio"] = df["loudness"] / (df["energy"] + 1e-6)
    df["dance_valence_product"] = df["danceability"] * df["valence"]
    df["energy_valence_product"] = df["energy"] * df["valence"]

    df["duration_min"] = df["duration_ms"] / 60000
    df["is_short"] = (df["duration_min"] < 2.5).astype(int)
    df["is_long"] = (df["duration_min"] > 5.0).astype(int)

    df["tempo_category"] = pd.cut(
        df["tempo"],
        bins=[-np.inf, 80, 110, 140, np.inf],
        labels=[0, 1, 2, 3]
    ).astype(int)

    df["mood_score"] = (df["danceability"] + df["valence"] + df["energy"]) / 3
    df["chill_score"] = (df["acousticness"] + (1 - df["energy"])) / 2

    df["genre_popularity_mean"] = df["track_genre"].map(genre_mean).fillna(global_mean)
    df["artist_popularity_mean"] = df["artists"].map(artist_mean).fillna(global_mean)
    df["artist_count"] = df["artists"].map(artist_count).fillna(0)
    df["genre_popularity_std"] = df["track_genre"].map(genre_std).fillna(genre_std.mean())
    df["genre_rank"] = df["track_genre"].map(genre_rank).fillna(genre_rank.mean())

    cols_drop = [
        "Unnamed: 0",
        "track_id",
        "artists",
        "album_name",
        "track_name",
        "explicit",
        "track_genre"
    ]

    df = df.drop(columns=[c for c in cols_drop if c in df.columns])
    df = df.reindex(columns=model_columns, fill_value=0)

    return df


HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Predicción Spotify</title>
</head>
<body style="font-family: Arial; max-width: 700px; margin: auto; padding-top: 40px;">
    <h1>Predicción de popularidad de canciones</h1>

    <p>Ingrese el nombre exacto de una canción existente en el dataset del proyecto.</p>

    <form method="POST" action="/predict">
        <label>Nombre de la canción:</label><br>
        <input name="track_name" value="{{ search_song or '' }}" required style="width: 320px;"><br><br>

        <button type="submit">Predecir popularidad</button>
    </form>

    {% if error %}
        <h3 style="color:red;">{{ error }}</h3>
    {% endif %}

    {% if prediction %}
        <hr>
        <h2>Resultado</h2>
        <p><b>Buscaste:</b> {{ search_song }}</p>
        <p><b>Canción encontrada:</b> {{ song }}</p>
        <p><b>Artista:</b> {{ artist }}</p>
        <p><b>Género:</b> {{ genre }}</p>
        <h3>Popularidad estimada: {{ prediction }}</h3>
    {% endif %}
</body>
</html>
"""


@app.route("/", methods=["GET"])
def home():
    search_song = request.args.get("song", "")
    return render_template_string(HTML, search_song=search_song)


@app.route("/predict", methods=["POST"])
def predict():
    search_song = request.form["track_name"].strip()
    song_name = search_song.lower()

    matches = data_full[
        data_full["track_name"].astype(str).str.lower() == song_name
    ]

    if matches.empty:
        return render_template_string(
            HTML,
            search_song=search_song,
            error="No se encontró coincidencia exacta en el dataset. Intente con otro nombre."
        )

    song = matches.iloc[[0]].copy()

    X = pretratamiento_api(song)

    pred_xgb = xgb_model.predict(X)[0]
    pred_lgb = lgb_model.predict(X)[0]

    prediction = (0.4 * pred_xgb) + (0.6 * pred_lgb)
    prediction = round(float(np.clip(prediction, 0, 100)), 2)

    return render_template_string(
        HTML,
        search_song=search_song,
        prediction=prediction,
        song=song["track_name"].iloc[0],
        artist=song["artists"].iloc[0],
        genre=song["track_genre"].iloc[0]
    )


@app.route("/predict", methods=["GET"])
def predict_from_url():
    search_song = request.args.get("song", "").strip()

    if not search_song:
        return render_template_string(
            HTML,
            error="Debe enviar una canción usando ?song=NombreCancion"
        )

    song_name = search_song.lower()

    matches = data_full[
        data_full["track_name"].astype(str).str.lower() == song_name
    ]

    if matches.empty:
        return render_template_string(
            HTML,
            search_song=search_song,
            error="No se encontró coincidencia exacta en el dataset. Intente con otro nombre."
        )

    song = matches.iloc[[0]].copy()

    X = pretratamiento_api(song)

    pred_xgb = xgb_model.predict(X)[0]
    pred_lgb = lgb_model.predict(X)[0]

    prediction = (0.4 * pred_xgb) + (0.6 * pred_lgb)
    prediction = round(float(np.clip(prediction, 0, 100)), 2)

    return render_template_string(
        HTML,
        search_song=search_song,
        prediction=prediction,
        song=song["track_name"].iloc[0],
        artist=song["artists"].iloc[0],
        genre=song["track_genre"].iloc[0]
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)