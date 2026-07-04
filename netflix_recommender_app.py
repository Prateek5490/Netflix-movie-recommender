"""
CineMatch AI — Content-Based Movie Recommendation Engine
==========================================================
A hybrid recommendation system combining:
  1. NLP / Content-Based Filtering (TF-IDF on plot Overview + Genre)
  2. Popularity & Rating-based Quality Scoring
into a single tunable Hybrid Score, served through an interactive Streamlit app.

Run locally with:
    streamlit run netflix_recommender_app.py

Author: Prateek Tripathi
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="CineMatch AI | Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# CUSTOM STYLING
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #e50914, #ff6b6b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle { color: #9ca3af; font-size: 1.05rem; margin-top: -8px; }
    .movie-card {
        background-color: #1a1d24;
        border-radius: 12px;
        padding: 14px;
        margin-bottom: 16px;
        border: 1px solid #2a2e37;
        transition: transform 0.15s ease;
    }
    .movie-card:hover { transform: translateY(-4px); border-color: #e50914; }
    .movie-title { font-size: 1.05rem; font-weight: 700; color: #ffffff; margin-bottom: 2px; }
    .movie-meta { color: #9ca3af; font-size: 0.82rem; }
    .match-badge {
        display: inline-block;
        background: linear-gradient(90deg, #e50914, #b0060f);
        color: white;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-top: 6px;
    }
    .genre-chip {
        display: inline-block;
        background-color: #2a2e37;
        color: #d1d5db;
        padding: 1px 8px;
        border-radius: 10px;
        font-size: 0.7rem;
        margin-right: 4px;
    }
    section[data-testid="stSidebar"] { background-color: #14161c; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# DATA LOADING & CACHING
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading movie database...")
def load_data(path="mymoviedb.csv"):
    df = pd.read_csv(path, lineterminator="\n")
    df.dropna(subset=["Overview", "Genre"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["Release_Year"] = pd.to_datetime(df["Release_Date"], errors="coerce").dt.year
    # weight genre words more heavily inside the text blob used for TF-IDF
    df["combined_features"] = (
        df["Overview"] + " " + df["Genre"].fillna("") + " " + df["Genre"].fillna("")
    )
    return df


@st.cache_resource(show_spinner="Training recommendation model...")
def build_model(df):
    tfidf = TfidfVectorizer(stop_words="english", max_features=8000)
    tfidf_matrix = tfidf.fit_transform(df["combined_features"])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    scaler = MinMaxScaler()
    quality = scaler.fit_transform(df[["Popularity", "Vote_Average"]])
    pop_norm, vote_norm = quality[:, 0], quality[:, 1]

    title_to_idx = {t.lower(): i for i, t in enumerate(df["Title"])}
    return cosine_sim, pop_norm, vote_norm, title_to_idx


def hybrid_recommend(df, cosine_sim, pop_norm, vote_norm, title_to_idx,
                      title, top_n=6, content_weight=0.65, genre_filter=None):
    key = title.lower()
    if key not in title_to_idx:
        return None
    idx = title_to_idx[key]
    quality_weight = 1 - content_weight
    quality_score = 0.5 * pop_norm + 0.5 * vote_norm
    hybrid_score = content_weight * cosine_sim[idx] + quality_weight * quality_score

    scores = list(enumerate(hybrid_score))
    scores = [s for s in scores if s[0] != idx]

    if genre_filter and genre_filter != "All":
        scores = [s for s in scores if genre_filter in df.iloc[s[0]]["Genre"]]

    scores = sorted(scores, key=lambda x: x[1], reverse=True)[:top_n]
    result_idx = [i for i, _ in scores]
    result = df.iloc[result_idx].copy()
    result["Match_Score"] = [round(s * 100, 1) for _, s in scores]
    return result


# ----------------------------------------------------------------------------
# LOAD DATA + MODEL
# ----------------------------------------------------------------------------
df = load_data()
cosine_sim, pop_norm, vote_norm, title_to_idx = build_model(df)
all_titles = sorted(df["Title"].unique())
all_genres = sorted(set(g for genres in df["Genre"].str.split(", ") for g in genres))

# ----------------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------------
st.markdown('<p class="main-title">🎬 CineMatch AI</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">A hybrid AI recommendation engine — content understanding (NLP) '
    'meets audience quality signals, across 9,800+ movies.</p>',
    unsafe_allow_html=True,
)
st.write("")

# ----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Recommendation Settings")
    selected_title = st.selectbox("Pick a movie you like", options=all_titles,
                                   index=all_titles.index("Spider-Man: No Way Home")
                                   if "Spider-Man: No Way Home" in all_titles else 0)
    top_n = st.slider("Number of recommendations", 3, 12, 6)
    content_weight = st.slider(
        "Content similarity vs. Quality weight", 0.0, 1.0, 0.65, 0.05,
        help="Higher = recommendations matched more by plot/genre similarity. "
             "Lower = recommendations biased toward highly popular & well-rated movies."
    )
    genre_filter = st.selectbox("Restrict to genre (optional)", options=["All"] + all_genres)

    st.markdown("---")
    st.markdown("### 📊 Dataset Snapshot")
    st.metric("Total Movies", f"{df.shape[0]:,}")
    st.metric("Genres Covered", len(all_genres))
    st.metric("Year Range", f"{int(df['Release_Year'].min())}–{int(df['Release_Year'].max())}")

    st.markdown("---")
    st.caption(
        "**How it works:** TF-IDF vectorizes each movie's plot summary + genre tags. "
        "Cosine similarity finds movies with the closest narrative content. This is "
        "blended with normalized Popularity & Vote Average to avoid recommending obscure, "
        "low-quality matches — a **Hybrid Recommender**, similar in spirit to how OTT "
        "platforms combine content and engagement signals."
    )

# ----------------------------------------------------------------------------
# MAIN: SELECTED MOVIE SUMMARY
# ----------------------------------------------------------------------------
sel_row = df[df["Title"] == selected_title].iloc[0]
col1, col2 = st.columns([1, 4])
with col1:
    if pd.notna(sel_row.get("Poster_Url")):
        st.image(sel_row["Poster_Url"], use_container_width=True)
with col2:
    st.subheader(sel_row["Title"])
    genre_chips = "".join(f'<span class="genre-chip">{g}</span>' for g in sel_row["Genre"].split(", "))
    st.markdown(genre_chips, unsafe_allow_html=True)
    st.write("")
    st.write(sel_row["Overview"])
    m1, m2, m3 = st.columns(3)
    m1.metric("⭐ Vote Average", f"{sel_row['Vote_Average']:.1f}")
    m2.metric("🔥 Popularity", f"{sel_row['Popularity']:.0f}")
    m3.metric("📅 Release Year", f"{int(sel_row['Release_Year'])}" if pd.notna(sel_row['Release_Year']) else "N/A")

st.markdown("---")
st.markdown(f"### Because you liked **{selected_title}**")

# ----------------------------------------------------------------------------
# RECOMMENDATIONS GRID
# ----------------------------------------------------------------------------
recommendations = hybrid_recommend(
    df, cosine_sim, pop_norm, vote_norm, title_to_idx,
    selected_title, top_n=top_n, content_weight=content_weight, genre_filter=genre_filter,
)

if recommendations is None or recommendations.empty:
    st.warning("No recommendations found for this filter combination. Try a different genre or movie.")
else:
    cols_per_row = 3
    rows = int(np.ceil(len(recommendations) / cols_per_row))
    rec_list = recommendations.to_dict("records")

    for r in range(rows):
        cols = st.columns(cols_per_row)
        for c in range(cols_per_row):
            i = r * cols_per_row + c
            if i >= len(rec_list):
                continue
            movie = rec_list[i]
            with cols[c]:
                st.markdown('<div class="movie-card">', unsafe_allow_html=True)
                if pd.notna(movie.get("Poster_Url")):
                    st.image(movie["Poster_Url"], use_container_width=True)
                st.markdown(f'<div class="movie-title">{movie["Title"]}</div>', unsafe_allow_html=True)
                genre_chips = "".join(
                    f'<span class="genre-chip">{g}</span>' for g in movie["Genre"].split(", ")[:3]
                )
                st.markdown(genre_chips, unsafe_allow_html=True)
                st.markdown(
                    f'<div class="movie-meta">⭐ {movie["Vote_Average"]:.1f} &nbsp;|&nbsp; '
                    f'🔥 {movie["Popularity"]:.0f} &nbsp;|&nbsp; 📅 '
                    f'{int(movie["Release_Year"]) if pd.notna(movie["Release_Year"]) else "N/A"}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(f'<span class="match-badge">{movie["Match_Score"]}% Match</span>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.caption(
    "Built with TF-IDF vectorization, cosine similarity & a hybrid weighted scoring model. "
    "Project by Prateek Tripathi | Data source: TMDB movie metadata (9,800+ titles)."
)
