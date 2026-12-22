import os
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
import threading
import cv2
import numpy as np
import requests
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model

from movie_recommender import MovieRecommender


def _load_local_env(env_path='.env'):
    """Load environment variables from a local .env file if present."""
    if not os.path.exists(env_path):
        return
    with open(env_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, val = line.split('=', 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_local_env()

# Initialize Flask App
app = Flask(__name__)

# TMDB API configuration & poster cache
TMDB_API_KEY = os.environ.get('TMDB_API_KEY', '').strip()
TMDB_READ_TOKEN = os.environ.get('TMDB_READ_TOKEN', '').strip()
TMDB_IMAGE_BASE = 'https://image.tmdb.org/t/p/w500'
poster_cache = {}
poster_cache_lock = threading.Lock()

# 1. Load trained emotion recognition model
print("Loading trained emotion model...")
emotion_model = load_model('emotion_model.h5')
model_lock = threading.Lock()
input_channels = emotion_model.input_shape[-1]
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
print(f"Emotion model loaded ({input_channels} channel(s)).")

# 2. Load Haar Cascade face detector
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 3. Initialize Movie Recommender (automatically loads movies_catalog.csv if present)
recommender = MovieRecommender()

# Emotion UI metadata
EMOTION_META = {
    'Happy': {'emoji': '😄', 'label': 'Happy', 'color': '#22c55e'},
    'Sad': {'emoji': '😢', 'label': 'Sad', 'color': '#3b82f6'},
    'Angry': {'emoji': '😠', 'label': 'Angry', 'color': '#ef4444'},
    'Surprise': {'emoji': '😲', 'label': 'Surprise', 'color': '#eab308'},
    'Fear': {'emoji': '😨', 'label': 'Fear', 'color': '#a855f7'},
    'Disgust': {'emoji': '🤢', 'label': 'Disgust', 'color': '#f97316'},
    'Neutral': {'emoji': '😐', 'label': 'Neutral', 'color': '#94a3b8'}
}


def decode_base64_image(image_data):
    """Decode a Base64-encoded browser image into an OpenCV BGR array."""
    if not isinstance(image_data, str) or not image_data.strip():
        return None
    if ',' in image_data:
        image_data = image_data.split(',', 1)[1]
    try:
        image_bytes = base64.b64decode(image_data, validate=True)
    except (binascii.Error, ValueError):
        return None
    np_arr = np.frombuffer(image_bytes, np.uint8)
    if np_arr.size == 0:
        return None
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


def _cache_poster(tmdb_id, value):
    with poster_cache_lock:
        if len(poster_cache) >= 5000:
            poster_cache.clear()
        poster_cache[tmdb_id] = value


def fetch_tmdb_poster(tmdb_id):
    """Fetch a movie poster URL from TMDB API with in-memory caching."""
    if not tmdb_id or (not TMDB_API_KEY and not TMDB_READ_TOKEN):
        return None

    with poster_cache_lock:
        if tmdb_id in poster_cache:
            return poster_cache[tmdb_id]

    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    headers = {'Accept': 'application/json'}
    params = {}
    if TMDB_READ_TOKEN:
        headers['Authorization'] = f"Bearer {TMDB_READ_TOKEN}"
    else:
        params['api_key'] = TMDB_API_KEY

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=2.5)
        if resp.status_code == 200:
            poster_path = resp.json().get('poster_path')
            poster_url = f"{TMDB_IMAGE_BASE}{poster_path}" if poster_path else None
            _cache_poster(tmdb_id, poster_url)
            return poster_url
        if resp.status_code == 404:
            _cache_poster(tmdb_id, None)
    except requests.RequestException:
        pass
    return None


def attach_posters(movies):
    """Concurrently enrich recommended movies with TMDB poster URLs."""
    if not movies or (not TMDB_API_KEY and not TMDB_READ_TOKEN):
        return movies

    def enrich(movie):
        movie['poster_url'] = fetch_tmdb_poster(movie.get('tmdb_id'))
        return movie

    with ThreadPoolExecutor(max_workers=min(len(movies), 10)) as executor:
        return list(executor.map(enrich, movies))


@app.route('/')
def index():
    """Serve the main MoodFlix web application."""
    return render_template('index.html', emotion_meta=EMOTION_META)


@app.route('/api/analyze-and-recommend', methods=['POST'])
def analyze_and_recommend():
    """
    Accept a webcam snapshot, detect the face, predict the emotion,
    and return matching movie recommendations.
    """
    try:
        data = request.get_json(silent=True)
        if not data or 'image' not in data:
            return jsonify({'success': False, 'error': 'No image was provided.'}), 400

        strategy = data.get('strategy', 'booster')
        if strategy not in ['booster', 'mirror']:
            strategy = 'booster'

        frame = decode_base64_image(data['image'])
        if frame is None:
            return jsonify({'success': False, 'error': 'Invalid or corrupted image data.'}), 400

        # Convert to grayscale for Haar Cascade face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        if len(faces) == 0:
            return jsonify({
                'success': False,
                'no_face': True,
                'error': 'No face detected. Please face the camera in good lighting and try again.'
            })

        # Pick the largest face in frame
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        (x, y, w, h) = faces[0]

        # Prepare 48x48 model input
        if input_channels == 1:
            roi = gray[y:y+h, x:x+w]
            roi_resized = cv2.resize(roi, (48, 48), interpolation=cv2.INTER_AREA)
            roi_input = roi_resized.astype('float32')
            roi_input = np.expand_dims(roi_input, axis=-1)
        else:
            roi = frame[y:y+h, x:x+w]
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            roi_resized = cv2.resize(roi_rgb, (48, 48), interpolation=cv2.INTER_AREA)
            roi_input = roi_resized.astype('float32')

        roi_input = np.expand_dims(roi_input, axis=0)  # (1, 48, 48, C)

        # Thread-safe inference for Gunicorn multi-threaded workers
        with model_lock:
            preds = emotion_model.predict(roi_input, verbose=0)[0]
        max_idx = int(np.argmax(preds))
        dominant_emotion = emotion_labels[max_idx]
        confidence = float(preds[max_idx] * 100)

        all_emotions = []
        for i, emo in enumerate(emotion_labels):
            all_emotions.append({
                'emotion': emo,
                'label': EMOTION_META[emo]['label'],
                'emoji': EMOTION_META[emo]['emoji'],
                'color': EMOTION_META[emo]['color'],
                'percentage': round(float(preds[i] * 100), 1)
            })
        all_emotions = sorted(all_emotions, key=lambda item: item['percentage'], reverse=True)

        target_genres = recommender.EMOTION_GENRE_MAP[strategy].get(dominant_emotion, [])
        movies = attach_posters(recommender.recommend(
            emotion=dominant_emotion,
            strategy=strategy,
            top_n=10,
            diverse=True
        ))

        return jsonify({
            'success': True,
            'emotion': {
                'name': dominant_emotion,
                'label': EMOTION_META[dominant_emotion]['label'],
                'emoji': EMOTION_META[dominant_emotion]['emoji'],
                'color': EMOTION_META[dominant_emotion]['color'],
                'confidence': round(confidence, 1),
                'target_genres': target_genres,
                'breakdown': all_emotions
            },
            'strategy': strategy,
            'movies': movies
        })

    except Exception as e:
        print(f"Error during emotion analysis: {e}")
        return jsonify({'success': False, 'error': 'Internal server error during analysis.'}), 500


@app.route('/api/recommend-manual', methods=['POST'])
def recommend_manual():
    """Endpoint for manual emotion selection without a camera."""
    try:
        data = request.get_json(silent=True) or {}
        emotion = data.get('emotion', 'Happy')
        strategy = data.get('strategy', 'booster')
        if strategy not in ['booster', 'mirror']:
            strategy = 'booster'

        target_genres = recommender.EMOTION_GENRE_MAP[strategy].get(emotion, [])
        movies = attach_posters(recommender.recommend(emotion=emotion, strategy=strategy, top_n=10, diverse=True))
        return jsonify({
            'success': True,
            'emotion': {
                'name': emotion,
                'label': EMOTION_META.get(emotion, {}).get('label', emotion),
                'emoji': EMOTION_META.get(emotion, {}).get('emoji', '🎬'),
                'color': EMOTION_META.get(emotion, {}).get('color', '#3b82f6'),
                'target_genres': target_genres
            },
            'strategy': strategy,
            'movies': movies
        })
    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        print(f"Error in manual recommendation: {e}")
        return jsonify({'success': False, 'error': 'Internal server error.'}), 500


@app.route('/api/featured', methods=['GET'])
def featured_movies():
    """Return top-rated films to populate the initial cinema grid on load."""
    try:
        movies = attach_posters(recommender.get_featured(top_n=10))
        return jsonify({'success': True, 'movies': movies})
    except Exception as e:
        print(f"Error loading featured movies: {e}")
        return jsonify({'success': False, 'error': 'Could not load featured films.'}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("\n" + "=" * 60)
    print("🚀 MoodFlix Web App is starting! Open in your browser:")
    print(f"👉 http://localhost:{port}")
    print("=" * 60 + "\n")
    app.run(host='0.0.0.0', port=port, debug=False)
