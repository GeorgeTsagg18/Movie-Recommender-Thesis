import os
import re
import pandas as pd


class MovieRecommender:
    """
    Σύστημα Συστάσεων Ταινιών βασισμένο σε Συναισθήματα και το MovieLens Dataset.
    Χρησιμοποιεί προ-υπολογισμένο κατάλογο (MovieLens 32M -> movies_catalog.csv)
    ή fallback στον φάκελο ml-latest-small, με τον αλγόριθμο Weighted Rating (IMDB formula).
    """

    # Χαρτογράφηση Συναισθημάτων σε Είδη Ταινιών (Genres)
    # - 'booster': Ανύψωση / Βελτίωση διάθεσης (Mood Repair)
    # - 'mirror': Ταίριασμα με την τρέχουσα διάθεση (Mood Congruence)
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

    # Είδη που εξαιρούνται στο Mood Booster για αρνητικά συναισθήματα,
    # ώστε να μην προτείνονται σκοτεινά/βίαια crime thrillers (π.χ. λόγω δευτερεύοντος tag Comedy).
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
        """Διορθώνει τίτλους με άρθρο στο τέλος (π.χ. 'Godfather, The' -> 'The Godfather')."""
        title = str(clean_title).strip() if pd.notnull(clean_title) and str(clean_title).strip() else str(full_title).strip()
        match = re.match(r'^(.+),\s*(The|A|An)(?:\s*\((.+)\))?$', title, flags=re.IGNORECASE)
        if match:
            main_part = match.group(1).strip()
            article = match.group(2)
            extra = f" ({match.group(3).strip()})" if match.group(3) else ""
            return f"{article} {main_part}{extra}"
        return title

    def _load_and_process_data(self):
        """Φόρτωση από έτοιμο movies_catalog.csv (32M) ή fallback σε ακατέργαστο MovieLens."""
        if self.catalog_path and os.path.exists(self.catalog_path):
            df = pd.read_csv(self.catalog_path, dtype={'imdbId': str})
            source_label = f"κατάλογο '{self.catalog_path}'"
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
            source_label = f"φάκελο '{self.data_dir}'"

        df['genres'] = df['genres'].fillna('')
        df['display_title'] = [
            self._format_display_title(ct, ft)
            for ct, ft in zip(df['clean_title'], df['title'])
        ]

        # Αυτόματη επιλογή κατωφλίου ψήφων ανάλογα με το μέγεθος του dataset
        if self.default_min_votes is None:
            self.default_min_votes = 500 if len(df) > 20000 else 20

        # Υπολογισμός Weighted Rating (IMDB Formula):
        # WR = (v / (v + m)) * R + (m / (v + m)) * C
        qualified = df[df['vote_count'] >= self.default_min_votes]
        C = qualified['avg_rating'].mean() if len(qualified) > 0 else df['avg_rating'].mean()
        m = self.default_min_votes

        v = df['vote_count']
        R = df['avg_rating']
        df['weighted_score'] = (v / (v + m) * R) + (m / (v + m) * C)

        self.combined_df = df
        print(f"Επιτυχής φόρτωση {len(df):,} ταινιών από {source_label} (C={C:.2f}, m={m}).")

    def recommend(self, emotion, strategy='booster', top_n=10, min_votes=None, diverse=True):
        """
        Προτείνει ταινίες με βάση το συναίσθημα.

        :param emotion: 'Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise'
        :param strategy: 'booster' (βελτίωση διάθεσης) ή 'mirror' (ταίριασμα διάθεσης)
        :param top_n: Πλήθος προτεινόμενων ταινιών
        :param min_votes: Ελάχιστος αριθμός ψήφων
        :param diverse: Αν True, επιλέγει τυχαία από τις κορυφαίες για ποικιλία σε κάθε κλήση
        :return: List of dicts με τις προτεινόμενες ταινίες
        """
        if emotion not in self.EMOTION_GENRE_MAP['booster']:
            raise ValueError(f"Μη έγκυρο συναίσθημα '{emotion}'.")
        if strategy not in self.EMOTION_GENRE_MAP:
            strategy = 'booster'

        target_genres = self.EMOTION_GENRE_MAP[strategy].get(emotion, [])
        threshold = min_votes if min_votes is not None else self.default_min_votes

        filtered = self.combined_df[self.combined_df['vote_count'] >= threshold]
        pattern = '|'.join(target_genres)
        matched = filtered[filtered['genres'].str.contains(pattern, case=False, na=False)].copy()

        # Εξαίρεση ακατάλληλων ειδών στο Mood Booster (με fallback αν αδειάσει η λίστα)
        if strategy == 'booster' and emotion in self.BOOSTER_EXCLUDE_GENRES:
            exclude_pattern = '|'.join(self.BOOSTER_EXCLUDE_GENRES[emotion])
            cleaned = matched[~matched['genres'].str.contains(exclude_pattern, case=False, na=False)]
            if len(cleaned) >= top_n:
                matched = cleaned

        # Καταμέτρηση πόσα από τα ζητούμενα είδη ταιριάζουν σε κάθε ταινία
        matched['genre_hits'] = matched['genres'].apply(
            lambda g_str: sum(1 for tg in target_genres if tg in g_str.split('|'))
        )

        # Συνδυαστικό rank score: κυριαρχεί το weighted_score, με ήπιο bonus συνάφειας ειδών
        matched['rank_score'] = matched['weighted_score'] + (matched['genre_hits'] * 0.08)
        sorted_movies = matched.sort_values(by='rank_score', ascending=False)

        if diverse and len(sorted_movies) > top_n:
            pool_size = min(len(sorted_movies), top_n * 5)
            candidates = sorted_movies.head(pool_size)
            selected = candidates.sample(n=top_n).sort_values(by='weighted_score', ascending=False)
        else:
            selected = sorted_movies.head(top_n)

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


if __name__ == '__main__':
    recommender = MovieRecommender()

    print("\n--- Δοκιμή Σύστασης για 'Sad' με Strategy 'booster' (Ανύψωση Διάθεσης) ---")
    for i, m in enumerate(recommender.recommend('Sad', strategy='booster', top_n=5, diverse=False), 1):
        print(f"{i}. {m['title']} ({m['year']}) - {', '.join(m['genres'])} | ⭐ {m['rating']}/5 ({m['votes']:,} ψήφοι)")

    print("\n--- Δοκιμή Σύστασης για 'Fear' με Strategy 'mirror' (Ταίριασμα Διάθεσης) ---")
    for i, m in enumerate(recommender.recommend('Fear', strategy='mirror', top_n=5, diverse=False), 1):
        print(f"{i}. {m['title']} ({m['year']}) - {', '.join(m['genres'])} | ⭐ {m['rating']}/5 ({m['votes']:,} ψήφοι)")
