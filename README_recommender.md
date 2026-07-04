# CineMatch AI — Hybrid Movie Recommendation Engine

A content-based + quality-aware movie recommendation system built with **TF-IDF, Cosine Similarity,
and a tunable Hybrid Scoring model**, served via an interactive **Streamlit** web app.

## How it works

1. **Content understanding (NLP):** Each movie's plot `Overview` is combined with its `Genre` tags
   and converted into TF-IDF vectors (5000–8000 features, English stopwords removed).
2. **Similarity computation:** Cosine similarity is computed between every pair of movies based on
   these vectors — this captures narrative/thematic closeness, not just shared genre labels.
3. **Quality signal:** `Popularity` and `Vote_Average` are min-max normalized into a 0–1 "quality score".
4. **Hybrid scoring:** Final recommendation score = `content_weight * content_similarity +
   (1 - content_weight) * quality_score`. The `content_weight` is a live slider in the app, so you
   can shift between "most similar plot" and "most popular & well-rated" recommendations.

This mirrors how real OTT platforms (Netflix, Prime Video) blend content signals with engagement
signals rather than relying on pure similarity, which tends to surface obscure or low-quality matches.

## Running it locally

```bash
pip install streamlit pandas scikit-learn numpy
streamlit run netflix_recommender_app.py
```

Make sure `mymoviedb.csv` is in the same folder as `netflix_recommender_app.py` (already included here).

## Features

- Live movie search + poster, overview, rating, popularity display
- Adjustable number of recommendations (3–12)
- Content vs. Quality weight slider (see how recommendations shift in real time)
- Optional genre filter
- "Match %" badge on every recommended movie card
- Sidebar dataset stats (total movies, genres, year range)

## Talking points for interviews

- **Why hybrid, not pure content-based:** Pure cosine similarity can surface obscure, poorly-rated
  movies that happen to share plot vocabulary. Blending in a popularity/rating signal keeps
  recommendations both *relevant* and *good*.
- **Why TF-IDF over simple keyword matching:** TF-IDF downweights common words ("a", "the", generic
  plot verbs) and upweights terms that are distinctive to a movie's specific story — genre tags were
  duplicated in the text blob to intentionally boost their weight in the vector space.
- **Why MinMaxScaler:** Popularity and Vote_Average are on very different numeric scales (Popularity
  can run into the thousands, Vote_Average is 0–10) — normalizing both to 0–1 before combining is
  necessary or Popularity would dominate the score.
- **Production extension ideas:** swap TF-IDF for sentence embeddings (e.g. `sentence-transformers`)
  for deeper semantic matching, add collaborative filtering once user rating/watch history data is
  available, and cache the similarity matrix in a vector database (FAISS/Pinecone) for scale.
