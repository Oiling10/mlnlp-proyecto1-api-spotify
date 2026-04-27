# Predicción de Popularidad de Canciones - Spotify

Proyecto desarrollado para Machine Learning & NLP.

## Objetivo

Predecir la popularidad de una canción usando modelos de Machine Learning entrenados con datos de Spotify.

## Modelo Final

Ensemble ponderado:

- 40% XGBoost
- 60% LightGBM

## API Web

El usuario solo ingresa el nombre de una canción y el sistema estima su popularidad.

## Tecnologías

- Python
- Flask
- XGBoost
- LightGBM
- Pandas
- AWS EC2

## Ejecución local

```bash
cd api
python app.py