# MoodFlix

An emotion-aware movie recommender built for a BSc thesis at the Department of Computer Science & Telecommunications, University of Thessaly.

Choose a mood manually or capture a webcam snapshot. **Mood Booster** suggests films intended to lift your mood. **Mood Mirror** suggests films that match it. Refresh the selection or switch strategies without taking another picture.

## Run locally

Use Python 3.12 and run commands from the repository root. The trained model and movie catalog are included.

```bash
git clone https://github.com/GeorgeTsagg18/Movie-Recommender-Thesis.git
cd Movie-Recommender-Thesis
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open [localhost on port 5000](http://localhost:5000). To enable posters, copy `.env.example` to `.env` and set either `TMDB_API_KEY` or `TMDB_READ_TOKEN`. Restart the app after editing the file. Without credentials, cards use genre artwork.

## Docker

```bash
docker build -t moodflix .
docker run --rm -p 7860:7860 moodflix
```

Open [localhost on port 7860](http://localhost:7860). Add `--env-file .env` before the image name to enable posters.

## How recommendations work

1. The browser sends one JPEG snapshot to Flask when you click **Analyze Mood**. OpenCV detects the largest face. The CNN classifies its expression into Angry, Disgust, Fear, Happy, Neutral, Sad or Surprise. Manual mood selection skips this step.
2. The most likely expression or the selected mood determines the target genres for the chosen strategy. For some negative moods, Booster excludes conflicting genres when enough films remain.
3. The MovieLens 32M catalog contains 84,432 rated films. The default threshold of 500 votes leaves 6,226 eligible films before genre filtering.
4. The baseline uses `WR = (v × R + m × C) / (v + m)`, where v is the vote count, R the movie average, m the vote threshold and C the mean rating across eligible movies. Each matching genre adds 0.08 to the ranking score.
5. The app samples ten films from up to fifty top candidates and displays them in descending WR order. TMDB supplies optional posters.

For repeatable example rankings, run `python movie_recommender.py` with sampling disabled by the script.

## 🧠 Model

A custom 4-block convolutional neural network built with TensorFlow/Keras and trained from scratch on the **FER2013** facial expression dataset.

| Component | Details |
|---|---|
| Input | 48×48 grayscale face images |
| Architecture | 4 convolutional blocks (64 → 128 → 256 → 512 filters), each with two Conv2D layers, Batch Normalization, ReLU, MaxPooling, and Dropout |
| Classifier head | Dense (512) + Batch Normalization + Dropout (0.4) → Softmax over 7 classes |
| Augmentation | Random horizontal flip, rotation, and zoom |
| Optimizer | Adam (learning rate 0.001) with `ReduceLROnPlateau` scheduling |
| Loss | Categorical cross-entropy |
| Training | 40 epochs, batch size 64 |

## Project files

| Path | Purpose |
|---|---|
| `app.py` | Flask routes, face detection, model inference and poster lookup |
| `movie_recommender.py` | Genre mappings, ranking and sampling |
| `templates/`, `static/` | HTML, CSS, JavaScript and images |
| `emotion_model.h5` | Trained Keras model |
| `movies_catalog.csv` | Aggregated MovieLens ratings and metadata |
| `scripts/` | Optional offline tools |

## Optional offline tools

Run these commands from the repository root. Training and catalog preparation overwrite the corresponding tracked files.

- `python scripts/webcam_test.py` opens the desktop webcam demo. Press **q** to quit.
- `python scripts/train_emotion_model.py` trains on FER2013 in `fer2013/train/` and uses `fer2013/test/` for validation. Each directory needs one subfolder per expression. The output is `emotion_model.h5`.
- `python scripts/prepare_dataset.py` reads `movies.csv`, `ratings.csv` and `links.csv` from `ml-32m/` in the project root and generates `movies_catalog.csv`.

If the catalog is missing, the local app can use [MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/) extracted to `ml-latest-small/`. The Docker build requires the full catalog.

## 🎬 Attribution & Data Sources

<a href="https://www.themoviedb.org/" target="_blank" rel="noopener noreferrer">
  <img src="static/img/tmdb-logo.svg" alt="TMDB Logo" width="160">
</a>

> This product uses the TMDB API but is not endorsed or certified by TMDB.

- Movie metadata and ratings aggregated from the [MovieLens 32M Dataset](https://grouplens.org/datasets/movielens/32m/) (GroupLens Research).
- Facial emotion recognition trained on the [FER-2013 Dataset](https://www.kaggle.com/datasets/msambare/fer2013).
- The aggregated catalog follows the [MovieLens 32M usage conditions and citation](docs/movielens-32m.txt).
