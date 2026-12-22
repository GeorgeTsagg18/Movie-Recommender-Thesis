import os
import re
import pandas as pd


class MovieRecommender:
    """
    Emotion-based movie recommendation engine using MovieLens data.
    Loads the pre-aggregated MovieLens 32M catalog (movies_catalog.csv) when present,
    falling back to ml-latest-small, and ranks films using the IMDB Weighted Rating formula.
    """

    # Emotion-to-genre mapping
    # - 'booster': Mood Repair (uplifting / feel-good movies)
    # - 'mirror': Mood Congruence (movies matching the current mood)
    EMOTION_GENRE_MAP = {
        'booster': {
            'Sad': ['Comedy', 'Animation', 'Adventure', 'Children', 'Musical'],
            'Angry': ['Comedy', 'Animation', 'Fantasy', 'Adventure', 'Sci-Fi'],
            'Fear': ['Comedy', 'Animation', 'Romance', 'Adventure'],
            'Disgust': ['Comedy', 'Animation', 'Adventure', 'Fantasy'],
            'Happy': ['Comedy', 'Adventure', 'Animation', 'Musical', 'Romance'],
            'Surprise': ['Sci-Fi', 'Mystery', 'Adventure', 'Fantasy'],
            'Neutral': ['Drama', 'Action', 'Comedy', 'Crime', 'Sci-Fi']
        },
        'mirror': {
            'Sad': ['Drama', 'Romance'],
            'Angry': ['Action', 'Crime', 'Thriller', 'War'],
            'Fear': ['Horror', 'Mystery', 'Thriller'],
            'Disgust': ['Horror', 'Crime', 'Mystery'],
            'Happy': ['Comedy', 'Adventure', 'Animation', 'Musical'],
            'Surprise': ['Mystery', 'Sci-Fi', 'Thriller'],
            'Neutral': ['Drama', 'Comedy', 'Action', 'Sci-Fi', 'Documentary']
        }
    }

    # Genres excluded in Mood Booster mode for negative emotions
    # to avoid dark/violent crime thrillers with secondary comedy tags.
    BOOSTER_EXCLUDE_GENRES = {
        'Sad': ['Horror', 'Crime', 'Thriller', 'War', 'Film-Noir'],
        'Angry': ['Horror', 'Crime', 'Thriller', 'War', 'Drama'],
        'Fear': ['Horror', 'Thriller', 'Crime', 'War'],
        'Disgust': ['Horror', 'Crime', 'Thriller', 'War']
    }

    def __init__(self, catalog_path='movies_catalog.csv', data_dir='ml-latest-small', default_min_votes=None):
        self.catalog_path = catalog_path
        self.data_dir = data_dir
        self.default_min_votes = default_min_votes
        self.combined_df = None
        self._load_and_process_data()

    @staticmethod
    def _format_display_title(clean_title, full_title):
        """Move trailing MovieLens articles to the front (e.g. 'Godfather, The' -> 'The Godfather')."""
        title = str(clean_title).strip() if pd.notnull(clean_title) and str(clean_title).strip() else str(full_title).strip()
        match = re.match(r'^(.+),\s*(The|A|An)(?:\s*\((.+)\))?$', title, flags=re.IGNORECASE)
        if match:
            main_part = match.group(1).strip()
            article = match.group(2)
            extra = f" ({match.group(3).strip()})" if match.group(3) else ""
            return f"{article} {main_part}{extra}"
        return title

    def _load_and_process_data(self):
        """Load pre-aggregated movies_catalog.csv (32M) or fall back to raw MovieLens CSVs."""
        if self.catalog_path and os.path.exists(self.catalog_path):
            df = pd.read_csv(self.catalog_path, dtype={'imdbId': str})
            source_label = f"catalog '{self.catalog_path}'"
        else:
            movies_path = os.path.join(self.data_dir, 'movies.csv')
            ratings_path = os.path.join(self.data_dir, 'ratings.csv')
            links_path = os.path.join(self.data_dir, 'links.csv')

            movies = pd.read_csv(movies_path)
            ratings = pd.read_csv(ratings_path)
            links = pd.read_csv(links_path, dtype={'imdbId': str})

            stats = ratings.groupby('movieId').agg(
                vote_count=('rating', 'count'),
                avg_rating=('rating', 'mean')
            ).reset_index()

            df = movies.merge(stats, on='movieId', how='inner')
            df = df.merge(links, on='movieId', how='left')
            df['year'] = df['title'].apply(lambda t: int(m.group(1)) if (m := re.search(r'\((\d{4})\)', str(t))) else pd.NA)
            df['clean_title'] = df['title'].apply(lambda t: re.sub(r'\s*\(\d{4}\)', '', str(t)).strip())
            source_label = f"directory '{self.data_dir}'"

        df['genres'] = df['genres'].fillna('')
        df['display_title'] = [
            self._format_display_title(ct, ft)
            for ct, ft in zip(df['clean_title'], df['title'])
        ]

        # Automatically select minimum vote threshold based on catalog size
        if self.default_min_votes is None:
            self.default_min_votes = 500 if len(df) > 20000 else 20

        # Compute Weighted Rating (IMDB Bayesian Mean):
        # WR = (v / (v + m)) * R + (m / (v + m)) * C
        qualified = df[df['vote_count'] >= self.default_min_votes]
        C = qualified['avg_rating'].mean() if len(qualified) > 0 else df['avg_rating'].mean()
        m = self.default_min_votes

        v = df['vote_count']
        R = df['avg_rating']
        df['weighted_score'] = (v / (v + m) * R) + (m / (v + m) * C)

        self.combined_df = df
        print(f"Loaded {len(df):,} movies from {source_label} (C={C:.2f}, m={m}).")

    def recommend(self, emotion, strategy='booster', top_n=10, min_votes=None, diverse=True):
        """
        Recommend movies based on the detected or selected emotion.

        :param emotion: 'Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise'
        :param strategy: 'booster' (Mood Repair) or 'mirror' (Mood Congruence)
        :param top_n: Number of movies to return
        :param min_votes: Minimum vote count threshold
        :param diverse: If True, sample from top candidates for variety across requests
        :return: List of JSON-serializable movie dicts
        """
        if emotion not in self.EMOTION_GENRE_MAP['booster']:
            raise ValueError(f"Invalid emotion '{emotion}'.")
        if strategy not in self.EMOTION_GENRE_MAP:
            strategy = 'booster'

        target_genres = self.EMOTION_GENRE_MAP[strategy].get(emotion, [])
        threshold = min_votes if min_votes is not None else self.default_min_votes

        filtered = self.combined_df[self.combined_df['vote_count'] >= threshold]
        pattern = '|'.join(target_genres)
        matched = filtered[filtered['genres'].str.contains(pattern, case=False, na=False)].copy()

        # Exclude clashing dark genres in Mood Booster mode (with fallback if too few remain)
        if strategy == 'booster' and emotion in self.BOOSTER_EXCLUDE_GENRES:
            exclude_pattern = '|'.join(self.BOOSTER_EXCLUDE_GENRES[emotion])
            cleaned = matched[~matched['genres'].str.contains(exclude_pattern, case=False, na=False)]
            if len(cleaned) >= top_n:
                matched = cleaned

        # Count matching target genres per film for subtle relevance tie-breaking
        matched['genre_hits'] = matched['genres'].apply(
            lambda g_str: sum(1 for tg in target_genres if tg in g_str.split('|'))
        )

        matched['rank_score'] = matched['weighted_score'] + (matched['genre_hits'] * 0.08)
        sorted_movies = matched.sort_values(by='rank_score', ascending=False)

        if diverse and len(sorted_movies) > top_n:
            pool_size = min(len(sorted_movies), top_n * 5)
            candidates = sorted_movies.head(pool_size)
            selected = candidates.sample(n=top_n).sort_values(by='weighted_score', ascending=False)
        else:
            selected = sorted_movies.head(top_n)

        return self._format_results(selected)

    @staticmethod
    def _format_results(selected):
        """Serialize selected DataFrame rows into JSON-ready movie dictionaries."""
        results = []
        for _, row in selected.iterrows():
            raw_imdb = str(row['imdbId']).strip() if pd.notnull(row['imdbId']) else ''
            imdb_clean = raw_imdb.split('.')[0].zfill(7) if raw_imdb and raw_imdb.lower() != 'nan' else None

            results.append({
                'movie_id': int(row['movieId']),
                'title': row['display_title'],
                'full_title': str(row['title']),
                'year': int(row['year']) if pd.notnull(row['year']) else None,
                'genres': [g for g in str(row['genres']).split('|') if g and g != '(no genres listed)'],
                'rating': round(float(row['avg_rating']), 1),
                'votes': int(row['vote_count']),
                'score': round(float(row['weighted_score']), 2),
                'tmdb_id': int(row['tmdbId']) if pd.notnull(row['tmdbId']) else None,
                'imdb_id': imdb_clean
            })
        return results

    def get_featured(self, top_n=10):
        """Return top-rated diverse films across the catalog for the initial showcase."""
        qualified = self.combined_df[self.combined_df['vote_count'] >= self.default_min_votes]
        sorted_movies = qualified.sort_values(by='weighted_score', ascending=False)
        pool = sorted_movies.head(min(len(sorted_movies), top_n * 4))
        selected = pool.sample(n=min(top_n, len(pool))).sort_values(by='weighted_score', ascending=False)
        return self._format_results(selected)


if __name__ == '__main__':
    recommender = MovieRecommender()

    print("\n--- Test Recommendation for 'Sad' with Strategy 'booster' ---")
    for i, m in enumerate(recommender.recommend('Sad', strategy='booster', top_n=5, diverse=False), 1):
        print(f"{i}. {m['title']} ({m['year']}) - {', '.join(m['genres'])} | ⭐ {m['rating']}/5 ({m['votes']:,} votes)")

    print("\n--- Test Recommendation for 'Fear' with Strategy 'mirror' ---")
    for i, m in enumerate(recommender.recommend('Fear', strategy='mirror', top_n=5, diverse=False), 1):
        print(f"{i}. {m['title']} ({m['year']}) - {', '.join(m['genres'])} | ⭐ {m['rating']}/5 ({m['votes']:,} votes)")
