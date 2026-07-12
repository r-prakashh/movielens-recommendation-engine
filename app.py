import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- UI Setup ---
st.set_page_config(page_title="MovieLens Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Real-World Movie Recommendation Engine")
st.write("This engine uses a real subset of the **MovieLens Dataset** to calculate text similarities across thousands of films using TF-IDF and Cosine Similarity.")

# --- Data Loading (Cached for performance) ---
@st.cache_data
@st.cache_data
def load_movielens_data():
    # Read the dataset locally (No internet connection required)
    movies = pd.read_csv("movies.csv")
    
    # Clean up genres string (replace pipes with spaces for the vectorizer)
    movies['genres_cleaned'] = movies['genres'].str.replace('|', ' ')
    
    # Remove any rows with missing titles or genres
    movies = movies.dropna(subset=['title', 'genres_cleaned'])
    
    # We can use the whole dataset now since reading locally is much faster
    return movies

@st.cache_resource
def compute_similarity(df):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['genres_cleaned'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

try:
    with st.spinner('Fetching real MovieLens dataset from repository...'):
        df = load_movielens_data()
        cosine_sim = compute_similarity(df)
    st.success(f"Successfully loaded {len(df)} real movies from the MovieLens dataset!")
except Exception as e:
    st.error(f"Failed to load public dataset. Error: {e}")
    st.stop()

# --- Recommendation Core ---
def get_content_recommendations(title, cosine_sim_matrix=cosine_sim, data_frame=df):
    if not data_frame['title'].str.contains(title, regex=False).any():
        return pd.DataFrame()
        
    idx = data_frame[data_frame['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top_matches = sim_scores[1:6] 
    movie_indices = [i[0] for i in top_matches]
    return data_frame[['title', 'genres']].iloc[movie_indices]

# --- UI Interaction Layer ---
st.markdown("---")

movie_list = df['title'].sort_values().values
selected_movie = st.selectbox("Type or select a movie to get recommendations:", movie_list)

if st.button("Generate Recommendations"):
    current_movie_info = df[df['title'] == selected_movie].iloc[0]
    st.info(f"**Selected Movie:** {current_movie_info['title']} | **Genres:** {current_movie_info['genres']}")
    
    with st.spinner('Analyzing mathematical vector spaces...'):
        recommendations = get_content_recommendations(selected_movie)
        
        if not recommendations.empty:
            st.subheader("🎯 Recommended for You")
            for index, row in recommendations.iterrows():
                st.write(f"🍿 **{row['title']}** — *{row['genres']}*")
        else:
            st.warning("No structural matches found for this specific record.")