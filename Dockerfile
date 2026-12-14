FROM python:3.12-slim

# Εγκατάσταση system libraries που απαιτεί η OpenCV σε Linux containers
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Non-root χρήστης (πρότυπο ασφαλείας για Hugging Face Spaces: UID 1000)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PORT=7860

WORKDIR $HOME/app

# Εγκατάσταση Python dependencies
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Αντιγραφή μόνο των απαραίτητων αρχείων για το Web App
COPY --chown=user app.py movie_recommender.py emotion_model.h5 ./
COPY --chown=user ml-latest-small/ ./ml-latest-small/
COPY --chown=user templates/ ./templates/
COPY --chown=user static/ ./static/

EXPOSE 7860

# Εκκίνηση Flask σε production mode με Gunicorn (χρησιμοποιεί το $PORT του cloud provider ή 7860)
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 120 app:app"]
