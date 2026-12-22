import os
import re
import time
import pandas as pd

def prepare_movielens_catalog(data_dir='ml-32m', output_file='movies_catalog.csv', chunksize=1_000_000):
    """
    Προ-επεξεργάζεται το μεγάλο dataset MovieLens (π.χ. ml-32m με 32M ratings)
    διαβάζοντας το ratings.csv σε chunks ώστε να μην καταναλώνει πολλή RAM.
    Παράγει ένα μικρό, έτοιμο CSV (~5-7 MB) με όλες τις ταινίες και τα στατιστικά τους.
    """
    start_time = time.time()
    movies_path = os.path.join(data_dir, 'movies.csv')
    ratings_path = os.path.join(data_dir, 'ratings.csv')
    links_path = os.path.join(data_dir, 'links.csv')

    if not os.path.exists(ratings_path):
        raise FileNotFoundError(f"Δεν βρέθηκε το {ratings_path}")

    print(f"1. Φόρτωση μεταδεδομένων ταινιών από '{data_dir}'...")
    movies = pd.read_csv(movies_path)
    links = pd.read_csv(links_path, dtype={'imdbId': str})

    print("2. Υπολογισμός στατιστικών από το ratings.csv σε chunks...")
    total_counts = None
    total_sums = None

    reader = pd.read_csv(
        ratings_path,
        usecols=['movieId', 'rating'],
        dtype={'movieId': 'int32', 'rating': 'float32'},
        chunksize=chunksize
    )

    for idx, chunk in enumerate(reader, 1):
        grouped = chunk.groupby('movieId')['rating'].agg(['count', 'sum'])
        if total_counts is None:
            total_counts = grouped['count'].astype('int64')
            total_sums = grouped['sum'].astype('float64')
        else:
            total_counts = total_counts.add(grouped['count'], fill_value=0).astype('int64')
            total_sums = total_sums.add(grouped['sum'], fill_value=0.0)
        print(f"   Επεξεργάστηκαν {idx * chunksize:,} γραμμές...")

    stats = pd.DataFrame({
        'movieId': total_counts.index.astype('int64'),
        'vote_count': total_counts.values,
        'avg_rating': (total_sums / total_counts).values
    })

    print("3. Συνένωση πινάκων και καθαρισμός τίτλων...")
    df = movies.merge(stats, on='movieId', how='inner')
    df = df.merge(links, on='movieId', how='left')

    def extract_year(title):
        match = re.search(r'\((\d{4})\)', str(title))
        return int(match.group(1)) if match else pd.NA

    def clean_title(title):
        return re.sub(r'\s*\(\d{4}\)', '', str(title)).strip()

    df['year'] = df['title'].apply(extract_year).astype('Int64')
    df['clean_title'] = df['title'].apply(clean_title)
    df['tmdbId'] = df['tmdbId'].astype('Int64')
    df['imdbId'] = df['imdbId'].fillna('').astype(str)
    df['avg_rating'] = df['avg_rating'].round(4)

    # Ταξινόμηση κατά πλήθος ψήφων φθίνουσα
    df = df.sort_values(by='vote_count', ascending=False).reset_index(drop=True)

    df.to_csv(output_file, index=False)
    elapsed = time.time() - start_time
    size_mb = os.path.getsize(output_file) / (1024 * 1024)
    print(f"\n✅ Ολοκληρώθηκε σε {elapsed:.1f}s!")
    print(f"   Αποθηκεύτηκε: '{output_file}' ({size_mb:.2f} MB)")
    print(f"   Συνολικές ταινίες με βαθμολογίες: {len(df):,}")
    print(f"   Ταινίες με >= 500 ψήφους: {(df['vote_count'] >= 500).sum():,}")

if __name__ == '__main__':
    prepare_movielens_catalog()
