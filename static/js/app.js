document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const video = document.getElementById('webcam');
    const canvas = document.getElementById('snapshot-canvas');
    const cameraPlaceholder = document.getElementById('camera-placeholder');
    const cameraStatus = document.getElementById('camera-status');
    const cameraAlert = document.getElementById('camera-alert');
    const scanOverlay = document.getElementById('scan-overlay');
    const btnToggleCamera = document.getElementById('btn-toggle-camera');
    const btnCapture = document.getElementById('btn-capture');

    // Emotion Results
    const resultPanel = document.getElementById('result-panel');
    const placeholderState = document.querySelector('.placeholder-state');
    const activeEmotion = document.getElementById('active-emotion');
    const dominantBox = document.getElementById('dominant-box');
    const dominantEmoji = document.getElementById('dominant-emoji');
    const dominantName = document.getElementById('dominant-name');
    const dominantConf = document.getElementById('dominant-conf');
    const targetGenresBox = document.getElementById('target-genres-box');
    const targetGenresList = document.getElementById('target-genres-list');
    const breakdownList = document.getElementById('breakdown-list');

    // Movie Recommendations
    const sectionKicker = document.getElementById('section-kicker');
    const sectionTitle = document.getElementById('section-title');
    const sectionSubtitle = document.getElementById('section-subtitle');
    const moviesGrid = document.getElementById('movies-grid');
    const btnRefresh = document.getElementById('btn-refresh-movies');

    // Controls
    const quickEmoButtons = document.querySelectorAll('.btn-emo');
    const strategyInputs = document.querySelectorAll('input[name="strategy"]');

    let stream = null;
    let isCameraRunning = false;
    let currentEmotion = null;
    let isRequestInFlight = false;

    const GENRE_PALETTES = {
        'Action': 'linear-gradient(135deg, #69231b 0%, #1b222a 100%)',
        'Adventure': 'linear-gradient(135deg, #135449 0%, #1b222a 100%)',
        'Animation': 'linear-gradient(135deg, #1d4975 0%, #2c214a 100%)',
        'Comedy': 'linear-gradient(135deg, #734712 0%, #1b222a 100%)',
        'Crime': 'linear-gradient(135deg, #4b1b2f 0%, #14181c 100%)',
        'Drama': 'linear-gradient(135deg, #2b3952 0%, #14181c 100%)',
        'Fantasy': 'linear-gradient(135deg, #40216b 0%, #1b222a 100%)',
        'Horror': 'linear-gradient(135deg, #591118 0%, #12161a 100%)',
        'Mystery': 'linear-gradient(135deg, #153c52 0%, #14181c 100%)',
        'Romance': 'linear-gradient(135deg, #611e41 0%, #1b222a 100%)',
        'Sci-Fi': 'linear-gradient(135deg, #0f4e61 0%, #1b222a 100%)',
        'Thriller': 'linear-gradient(135deg, #453219 0%, #14181c 100%)'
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

    function setBusyState(busy) {
        isRequestInFlight = busy;
        btnRefresh.disabled = busy;
        btnCapture.disabled = busy || !isCameraRunning;
        quickEmoButtons.forEach(btn => {
            btn.disabled = busy;
        });
    }

    function showSkeletons(count = 10) {
        moviesGrid.innerHTML = '';
        for (let i = 0; i < count; i++) {
            const skel = document.createElement('div');
            skel.className = 'skeleton-card';
            moviesGrid.appendChild(skel);
        }
    }

    async function loadFeaturedMovies() {
        showSkeletons(10);
        try {
            const res = await fetch('/api/featured');
            const data = await res.json();
            if (data.success && !currentEmotion) {
                sectionKicker.textContent = 'POPULAR ON MOODFLIX · TOP RATED';
                sectionTitle.textContent = 'Featured Cinema Picks';
                sectionSubtitle.textContent = 'Top-rated films across 32M MovieLens ratings · Scan your mood above to personalize';
                renderMovies(data.movies);
            }
        } catch (err) {
            console.error('Featured movies error:', err);
        }
    }

    async function fetchManualRecommendations(emotion, updateEmotionCard = true) {
        if (isRequestInFlight) return;
        setBusyState(true);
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
                    updateGenrePills(data.emotion.target_genres);
                    renderMovies(data.movies, data.emotion, data.strategy);
                }
            } else {
                showAlert(data.error || 'Failed to load recommendations.');
            }
        } catch (err) {
            console.error('API error:', err);
            showAlert('Could not connect to the server.');
        } finally {
            setBusyState(false);
        }
    }

    // 1. Camera Toggle (Start / Stop)
    btnToggleCamera.addEventListener('click', async () => {
        if (!isCameraRunning) {
            await startCamera();
        } else {
            stopCamera();
        }
    });

    async function startCamera() {
        clearAlert();
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            showAlert('Camera API is not supported in this browser or requires HTTPS.');
            cameraStatus.textContent = 'UNAVAILABLE';
            return;
        }

        try {
            cameraStatus.textContent = 'CONNECTING...';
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
            btnToggleCamera.innerHTML = '<span class="btn-icon">■</span> Stop Camera';
            btnToggleCamera.classList.remove('btn-secondary');
            btnToggleCamera.classList.add('btn-outline');
            btnCapture.disabled = isRequestInFlight;
            cameraStatus.textContent = 'LIVE';
            cameraStatus.classList.add('active');
        } catch (err) {
            console.error('Camera access error:', err);
            showAlert('Could not access the camera. Please make sure browser camera permissions are allowed.');
            cameraStatus.textContent = 'ERROR';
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
        btnToggleCamera.innerHTML = '<span class="btn-icon">▶</span> Start Camera';
        btnToggleCamera.classList.remove('btn-outline');
        btnToggleCamera.classList.add('btn-secondary');
        btnCapture.disabled = true;
        cameraStatus.textContent = 'INACTIVE';
        cameraStatus.classList.remove('active');
        clearAlert();
    }

    // 2. Capture Snapshot & Send to Flask Backend
    btnCapture.addEventListener('click', async () => {
        if (!isCameraRunning || isRequestInFlight) return;
        clearAlert();

        if (!video.videoWidth || !video.videoHeight) {
            showAlert('Camera is still warming up. Please try again in a second.');
            return;
        }

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

        const imageData = canvas.toDataURL('image/jpeg', 0.85);
        const strategy = getSelectedStrategy();

        scanOverlay.style.display = 'block';
        setBusyState(true);
        btnCapture.textContent = 'Analyzing...';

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
                showAlert(data.error || 'An error occurred during emotion analysis.');
            }
        } catch (err) {
            console.error('API error:', err);
            showAlert('Could not connect to the server.');
        } finally {
            scanOverlay.style.display = 'none';
            btnCapture.innerHTML = '<span class="btn-icon">⚡</span> Analyze Mood';
            setBusyState(false);
        }
    });

    // 3. Manual Emotion Selection (No Camera Required)
    quickEmoButtons.forEach(btn => {
        btn.addEventListener('click', async () => {
            const emo = btn.getAttribute('data-emo');
            setActiveManualButton(emo);
            await fetchManualRecommendations(emo, true);
        });
    });

    // 4. Auto-Refresh Recommendations When Switching Strategy (Booster <-> Mirror)
    strategyInputs.forEach(input => {
        input.addEventListener('change', async () => {
            if (currentEmotion) {
                await fetchManualRecommendations(currentEmotion, false);
            }
        });
    });

    // 5. Refresh Picks Button
    btnRefresh.addEventListener('click', async () => {
        if (!currentEmotion) {
            await loadFeaturedMovies();
            return;
        }
        await fetchManualRecommendations(currentEmotion, false);
    });

    function updateGenrePills(genres) {
        if (genres && genres.length > 0) {
            targetGenresBox.style.display = 'block';
            targetGenresList.innerHTML = genres
                .map(g => `<span class="target-genre-pill">${escapeHtml(g)}</span>`)
                .join('');
        } else {
            targetGenresBox.style.display = 'none';
        }
    }

    // 6. Render Results
    function renderResults(data) {
        currentEmotion = data.emotion.name;

        placeholderState.style.display = 'none';
        activeEmotion.style.display = 'block';

        // Dynamic mood accent color on result panel
        const moodColor = data.emotion.color || '#00e054';
        resultPanel.style.borderColor = moodColor;
        dominantBox.style.borderColor = moodColor;

        dominantEmoji.textContent = data.emotion.emoji;
        dominantName.textContent = data.emotion.label || data.emotion.name;
        if (data.emotion.confidence !== undefined && data.emotion.confidence !== null) {
            dominantConf.textContent = `${data.emotion.confidence}%`;
            dominantConf.parentElement.style.display = 'inline-block';
        } else {
            dominantConf.parentElement.style.display = 'none';
        }

        updateGenrePills(data.emotion.target_genres);

        breakdownList.innerHTML = '';
        if (data.emotion.breakdown && data.emotion.breakdown.length > 0) {
            document.querySelector('.breakdown-container').style.display = 'block';
            data.emotion.breakdown.forEach(item => {
                const row = document.createElement('div');
                row.className = 'breakdown-item';
                row.innerHTML = `
                    <span class="emo-name">${item.emoji} ${escapeHtml(item.label || item.emotion)}</span>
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
        moviesGrid.innerHTML = '';

        if (emotionMeta) {
            const stratLabel = strategy === 'mirror' ? 'Mood Mirror (Match)' : 'Mood Booster (Uplift)';
            const emoLabel = emotionMeta.label || emotionMeta.name;
            sectionKicker.textContent = `CURATED FOR ${emoLabel.toUpperCase()} MOOD`;
            sectionTitle.textContent = 'Recommended Movies';
            sectionSubtitle.textContent = `${emotionMeta.emoji} ${emoLabel} · Strategy: ${stratLabel} · Ranked by MovieLens Weighted Rating`;
        }

        if (!movies || movies.length === 0) {
            moviesGrid.innerHTML = '<p class="no-movies">No recommendations found.</p>';
            return;
        }

        movies.forEach(movie => {
            const card = document.createElement('article');
            card.className = 'movie-card';

            const safeTitle = escapeHtml(movie.title);
            const firstGenre = (movie.genres && movie.genres.length > 0) ? movie.genres[0] : 'Drama';
            const bannerBg = GENRE_PALETTES[firstGenre] || 'linear-gradient(135deg, #2b3952 0%, #14181c 100%)';
            const monogram = safeTitle ? safeTitle.charAt(0).toUpperCase() : '🎬';

            const overlayGenres = (movie.genres || []).slice(0, 3)
                .map(g => `<span class="genre-tag">${escapeHtml(g)}</span>`)
                .join('');

            const tmdbLink = movie.tmdb_id
                ? `<a href="https://www.themoviedb.org/movie/${movie.tmdb_id}" target="_blank" rel="noopener noreferrer" class="btn-movie">View on TMDB ↗</a>`
                : '';
            const imdbLink = movie.imdb_id
                ? `<a href="https://www.imdb.com/title/tt${movie.imdb_id}" target="_blank" rel="noopener noreferrer" class="btn-movie btn-movie-imdb">View on IMDb ↗</a>`
                : '';

            const mobileTmdb = movie.tmdb_id
                ? `<a href="https://www.themoviedb.org/movie/${movie.tmdb_id}" target="_blank" rel="noopener noreferrer" class="mobile-link">TMDB ↗</a>`
                : '';
            const mobileImdb = movie.imdb_id
                ? `<a href="https://www.imdb.com/title/tt${movie.imdb_id}" target="_blank" rel="noopener noreferrer" class="mobile-link">IMDb ↗</a>`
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

                    <div class="poster-overlay">
                        <div class="overlay-info">
                            <h4>${safeTitle}${movie.year ? ` (${movie.year})` : ''}</h4>
                            <p class="overlay-stats">
                                <strong>★ ${movie.rating} / 5.0</strong> · ${movie.votes.toLocaleString('en-US')} votes
                            </p>
                            <div class="overlay-genres">${overlayGenres}</div>
                        </div>
                        <div class="overlay-actions">
                            ${tmdbLink}
                            ${imdbLink}
                        </div>
                    </div>
                </div>

                <div class="movie-card-footer">
                    <h3 class="movie-title" title="${safeTitle}">${safeTitle}</h3>
                    <div class="movie-meta-bar">
                        <div class="star-rating" title="Average rating: ${movie.rating}/5">
                            <span class="stars-green">${renderStars(movie.rating)}</span>
                            <span class="rating-num">${movie.rating}</span>
                        </div>
                        <span class="votes-badge">${movie.votes.toLocaleString('en-US')} votes</span>
                    </div>
                    <div class="mobile-quick-links">
                        ${mobileTmdb}
                        ${mobileImdb}
                    </div>
                </div>
            `;
            moviesGrid.appendChild(card);
        });
    }

    // Load featured cinema picks immediately so the page feels rich on first visit
    loadFeaturedMovies();
});
