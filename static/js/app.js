document.addEventListener('DOMContentLoaded', () => {
    // Στοιχεία DOM
    const video = document.getElementById('webcam');
    const canvas = document.getElementById('snapshot-canvas');
    const cameraPlaceholder = document.getElementById('camera-placeholder');
    const cameraStatus = document.getElementById('camera-status');
    const cameraAlert = document.getElementById('camera-alert');
    const scanOverlay = document.getElementById('scan-overlay');
    const btnToggleCamera = document.getElementById('btn-toggle-camera');
    const btnCapture = document.getElementById('btn-capture');

    // Αποτελέσματα Συναισθήματος
    const placeholderState = document.querySelector('.placeholder-state');
    const activeEmotion = document.getElementById('active-emotion');
    const dominantEmoji = document.getElementById('dominant-emoji');
    const dominantName = document.getElementById('dominant-name');
    const dominantConf = document.getElementById('dominant-conf');
    const breakdownList = document.getElementById('breakdown-list');

    // Προτάσεις Ταινιών
    const recSection = document.getElementById('recommendations-section');
    const sectionSubtitle = document.getElementById('section-subtitle');
    const moviesGrid = document.getElementById('movies-grid');
    const btnRefresh = document.getElementById('btn-refresh-movies');

    // Επιλογές & κουμπιά
    const quickEmoButtons = document.querySelectorAll('.btn-emo');
    const strategyInputs = document.querySelectorAll('input[name="strategy"]');

    let stream = null;
    let isCameraRunning = false;
    let currentEmotion = null;
    let isFetchingMovies = false;

    // Ατμοσφαιρικές παλέτες ανά κύριο είδος ταινίας
    const GENRE_PALETTES = {
        'Action': 'linear-gradient(135deg, #5c241b 0%, #1c222d 100%)',
        'Adventure': 'linear-gradient(135deg, #164e45 0%, #1b2432 100%)',
        'Animation': 'linear-gradient(135deg, #1e4268 0%, #2d2246 100%)',
        'Comedy': 'linear-gradient(135deg, #6b4313 0%, #242936 100%)',
        'Crime': 'linear-gradient(135deg, #431c2c 0%, #1a202c 100%)',
        'Drama': 'linear-gradient(135deg, #2b354b 0%, #151921 100%)',
        'Fantasy': 'linear-gradient(135deg, #3b2260 0%, #1a2335 100%)',
        'Horror': 'linear-gradient(135deg, #4f1218 0%, #13161c 100%)',
        'Mystery': 'linear-gradient(135deg, #183649 0%, #171c26 100%)',
        'Romance': 'linear-gradient(135deg, #58203c 0%, #211f2e 100%)',
        'Sci-Fi': 'linear-gradient(135deg, #124957 0%, #182336 100%)',
        'Thriller': 'linear-gradient(135deg, #3d2e1b 0%, #181c24 100%)'
    };

    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function renderStars(rating) {
        const fullStars = Math.floor(rating);
        const hasHalf = (rating - fullStars) >= 0.4;
        let stars = '★'.repeat(Math.min(fullStars, 5));
        if (hasHalf && fullStars < 5) stars += '½';
        return stars;
    }

    function showAlert(message) {
        cameraAlert.textContent = message;
        cameraAlert.style.display = 'block';
    }

    function clearAlert() {
        cameraAlert.textContent = '';
        cameraAlert.style.display = 'none';
    }

    function setActiveManualButton(emo) {
        quickEmoButtons.forEach(btn => {
            btn.classList.toggle('active', btn.getAttribute('data-emo') === emo);
        });
    }

    function getSelectedStrategy() {
        return document.querySelector('input[name="strategy"]:checked').value;
    }

    async function fetchManualRecommendations(emotion, updateEmotionCard = true) {
        if (isFetchingMovies) return;
        isFetchingMovies = true;
        btnRefresh.disabled = true;
        clearAlert();

        try {
            const res = await fetch('/api/recommend-manual', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ emotion: emotion, strategy: getSelectedStrategy() })
            });
            const data = await res.json();
            if (data.success) {
                if (updateEmotionCard) {
                    renderResults(data);
                } else {
                    renderMovies(data.movies, data.emotion, data.strategy);
                }
            } else {
                showAlert(data.error || 'Αποτυχία φόρτωσης προτάσεων.');
            }
        } catch (err) {
            console.error('API error:', err);
            showAlert('Αποτυχία επικοινωνίας με τον server.');
        } finally {
            isFetchingMovies = false;
            btnRefresh.disabled = false;
        }
    }

    // 1. Διαχείριση Κάμερας (Start / Stop)
    btnToggleCamera.addEventListener('click', async () => {
        if (!isCameraRunning) {
            await startCamera();
        } else {
            stopCamera();
        }
    });

    async function startCamera() {
        clearAlert();
        try {
            cameraStatus.textContent = 'ΣΥΝΔΕΣΗ...';
            stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: 'user'
                },
                audio: false
            });

            video.srcObject = stream;
            video.style.display = 'block';
            cameraPlaceholder.style.display = 'none';

            isCameraRunning = true;
            btnToggleCamera.innerHTML = '<span class="btn-icon">■</span> Διακοπή Κάμερας';
            btnToggleCamera.classList.remove('btn-secondary');
            btnToggleCamera.classList.add('btn-outline');
            btnCapture.disabled = false;
            cameraStatus.textContent = 'LIVE';
            cameraStatus.classList.add('active');
        } catch (err) {
            console.error('Σφάλμα πρόσβασης στην κάμερα:', err);
            showAlert('Δεν ήταν δυνατή η πρόσβαση στην κάμερα. Βεβαιώσου ότι έχεις δώσει άδεια στον browser!');
            cameraStatus.textContent = 'ΣΦΑΛΜΑ';
        }
    }

    function stopCamera() {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            video.srcObject = null;
        }
        video.style.display = 'none';
        cameraPlaceholder.style.display = 'flex';
        isCameraRunning = false;
        btnToggleCamera.innerHTML = '<span class="btn-icon">▶</span> Έναρξη Κάμερας';
        btnToggleCamera.classList.remove('btn-outline');
        btnToggleCamera.classList.add('btn-secondary');
        btnCapture.disabled = true;
        cameraStatus.textContent = 'ΑΝΕΝΕΡΓΗ';
        cameraStatus.classList.remove('active');
        clearAlert();
    }

    // 2. Λήψη Snapshot και Αποστολή στο Flask Backend
    btnCapture.addEventListener('click', async () => {
        if (!isCameraRunning) return;
        clearAlert();

        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

        const imageData = canvas.toDataURL('image/jpeg', 0.85);
        const strategy = getSelectedStrategy();

        scanOverlay.style.display = 'block';
        btnCapture.disabled = true;
        btnCapture.textContent = 'Ανάλυση...';

        try {
            const res = await fetch('/api/analyze-and-recommend', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: imageData, strategy: strategy })
            });

            const data = await res.json();
            if (data.success) {
                setActiveManualButton(null);
                renderResults(data);
            } else {
                showAlert(data.error || 'Προέκυψε σφάλμα κατά την ανάλυση.');
            }
        } catch (err) {
            console.error('API error:', err);
            showAlert('Αποτυχία επικοινωνίας με τον server.');
        } finally {
            scanOverlay.style.display = 'none';
            btnCapture.disabled = !isCameraRunning;
            btnCapture.innerHTML = '<span class="btn-icon">⚡</span> Ανάλυση Διάθεσης';
        }
    });

    // 3. Χειροκίνητη επιλογή συναισθήματος (χωρίς κάμερα)
    quickEmoButtons.forEach(btn => {
        btn.addEventListener('click', async () => {
            const emo = btn.getAttribute('data-emo');
            setActiveManualButton(emo);
            await fetchManualRecommendations(emo, true);
        });
    });

    // 4. Αυτόματη ανανέωση ταινιών όταν αλλάζει η στρατηγική (Booster <-> Mirror)
    strategyInputs.forEach(input => {
        input.addEventListener('change', async () => {
            if (currentEmotion) {
                await fetchManualRecommendations(currentEmotion, false);
            }
        });
    });

    // 5. Κουμπί Ανανέωσης Προτάσεων
    btnRefresh.addEventListener('click', async () => {
        if (!currentEmotion) return;
        await fetchManualRecommendations(currentEmotion, false);
    });

    // 6. Εμφάνιση Αποτελεσμάτων στο UI
    function renderResults(data) {
        currentEmotion = data.emotion.name;

        placeholderState.style.display = 'none';
        activeEmotion.style.display = 'block';

        dominantEmoji.textContent = data.emotion.emoji;
        dominantName.textContent = `${data.emotion.label_el} (${data.emotion.name})`;
        if (data.emotion.confidence) {
            dominantConf.textContent = `${data.emotion.confidence}%`;
            dominantConf.parentElement.style.display = 'inline-block';
        } else {
            dominantConf.parentElement.style.display = 'none';
        }

        breakdownList.innerHTML = '';
        if (data.emotion.breakdown && data.emotion.breakdown.length > 0) {
            document.querySelector('.breakdown-container').style.display = 'block';
            data.emotion.breakdown.forEach(item => {
                const row = document.createElement('div');
                row.className = 'breakdown-item';
                row.innerHTML = `
                    <span class="emo-name">${item.emoji} ${item.label_el}</span>
                    <div class="bar-wrapper">
                        <div class="bar-fill" style="width: ${item.percentage}%; background-color: ${item.color};"></div>
                    </div>
                    <span class="emo-pct">${item.percentage}%</span>
                `;
                breakdownList.appendChild(row);
            });
        } else {
            document.querySelector('.breakdown-container').style.display = 'none';
        }

        renderMovies(data.movies, data.emotion, data.strategy);
    }

    function renderMovies(movies, emotionMeta, strategy) {
        recSection.style.display = 'block';
        moviesGrid.innerHTML = '';

        if (emotionMeta && sectionSubtitle) {
            const stratLabel = strategy === 'mirror' ? 'Mood Mirror (Ταίριασμα)' : 'Mood Booster (Ανύψωση)';
            sectionSubtitle.textContent = `${emotionMeta.emoji} ${emotionMeta.label_el} · Στρατηγική: ${stratLabel} · Κατάταξη MovieLens Weighted Rating`;
        }

        if (!movies || movies.length === 0) {
            moviesGrid.innerHTML = '<p class="no-movies">Δεν βρέθηκαν προτάσεις.</p>';
            return;
        }

        movies.forEach(movie => {
            const card = document.createElement('article');
            card.className = 'movie-card';

            const safeTitle = escapeHtml(movie.title);
            const firstGenre = (movie.genres && movie.genres.length > 0) ? movie.genres[0] : 'Drama';
            const bannerBg = GENRE_PALETTES[firstGenre] || 'linear-gradient(135deg, #2b354b 0%, #151921 100%)';
            const monogram = safeTitle ? safeTitle.charAt(0).toUpperCase() : '🎬';

            const visibleGenres = (movie.genres || []).slice(0, 3)
                .map(g => `<span class="genre-tag">${escapeHtml(g)}</span>`)
                .join('');

            const tmdbLink = movie.tmdb_id
                ? `<a href="https://www.themoviedb.org/movie/${movie.tmdb_id}" target="_blank" rel="noopener noreferrer" class="btn-movie">TMDB ↗</a>`
                : '';
            const imdbLink = movie.imdb_id
                ? `<a href="https://www.imdb.com/title/tt${movie.imdb_id}" target="_blank" rel="noopener noreferrer" class="btn-movie btn-movie-imdb">IMDb ↗</a>`
                : '';

            const fallbackHtml = `
                <div class="poster-fallback-center">
                    <div class="poster-center-emblem" aria-hidden="true">${monogram}</div>
                    <span class="poster-fallback-label">${escapeHtml(firstGenre)}</span>
                </div>
            `;

            const posterHtml = movie.poster_url
                ? `<img src="${escapeHtml(movie.poster_url)}" alt="${safeTitle}" class="poster-img" loading="lazy" onerror="this.style.display='none'; this.nextElementSibling.style.display='block';">
                   <div class="poster-fallback-center" style="display:none;">
                       <div class="poster-center-emblem" aria-hidden="true">${monogram}</div>
                       <span class="poster-fallback-label">${escapeHtml(firstGenre)}</span>
                   </div>`
                : fallbackHtml;

            card.innerHTML = `
                <div class="poster-banner" style="background: ${bannerBg};">
                    ${posterHtml}
                    <div class="poster-top">
                        ${movie.year ? `<span class="poster-year">${movie.year}</span>` : '<span></span>'}
                        <span class="poster-score-pill">WR ${movie.score}</span>
                    </div>
                </div>

                <div class="movie-card-body">
                    <div>
                        <h3 class="movie-title" title="${safeTitle}">${safeTitle}</h3>
                    </div>

                    <div class="poster-genres">${visibleGenres}</div>

                    <div class="movie-meta-bar">
                        <div class="star-rating" title="Μέση βαθμολογία: ${movie.rating}/5">
                            <span class="stars-gold">${renderStars(movie.rating)}</span>
                            <span class="rating-num">${movie.rating}</span>
                        </div>
                        <span class="votes-badge">${movie.votes.toLocaleString('el-GR')} ψήφοι</span>
                    </div>

                    <div class="movie-actions">
                        ${tmdbLink}
                        ${imdbLink}
                    </div>
                </div>
            `;
            moviesGrid.appendChild(card);
        });
    }
});
