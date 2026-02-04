import pandas as pd
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_FILE = BASE_DIR / "movie_documents.json"


def load_data():
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    tags = pd.read_csv(DATA_DIR / "tags.csv")
    return movies, ratings, tags


def build_documents():
    movies, ratings, tags = load_data()

    # Aggregate ratings
    rating_stats = (
        ratings.groupby("movieId")
        .agg(
            avg_rating=("rating", "mean"),
            rating_count=("rating", "count"),
        )
        .reset_index()
    )

    # Aggregate tags
    tag_stats = (
        tags.groupby("movieId")["tag"]
        .apply(lambda x: sorted(set(x)))
        .reset_index()
    )

    df = movies.merge(rating_stats, on="movieId", how="left")
    df = df.merge(tag_stats, on="movieId", how="left")

    df["avg_rating"] = df["avg_rating"].fillna(0.0)
    df["rating_count"] = df["rating_count"].fillna(0).astype(int)
    df["tag"] = df["tag"].apply(lambda x: x if isinstance(x, list) else [])

    documents = []

    for _, row in df.iterrows():
        text = (
            f"Movie title: {row.title}. "
            f"Genres: {row.genres}. "
            f"Average rating: {round(row.avg_rating, 2)} "
            f"from {row.rating_count} user ratings. "
            f"User tags: {', '.join(row.tag) if row.tag else 'None'}."
        )

        documents.append(
            {
                "movieId": int(row.movieId),
                "title": row.title,
                "genres": row.genres,
                "avg_rating": round(row.avg_rating, 2),
                "rating_count": row.rating_count,
                "tags": row.tag,
                "text": text,
            }
        )

    return documents


def main():
    docs = build_documents()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2, ensure_ascii=False)

    print(f"✅ {len(docs)} movie documents saved to:")
    print(f"   {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
