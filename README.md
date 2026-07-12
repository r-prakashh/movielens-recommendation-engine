# 🎬 MovieLens Recommendation Engine

An interactive, machine-learning-powered movie recommendation system built with **Python, Scikit-Learn, and Streamlit**. 

This application processes the official **MovieLens dataset** to generate highly accurate, content-based recommendations using Natural Language Processing (NLP) techniques on movie metadata.

## 🚀 Live Demo (Local)
![Streamlit App Interface](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)

---

## 🧠 How It Works (The Math)

This engine utilizes **Content-Based Filtering** to recommend movies similar to a user's selection. 

1. **Data Ingestion:** Loads the `movies.csv` dataset, filtering and cleaning categorical metadata (Genres).
2. **TF-IDF Vectorization:** Utilizes Scikit-Learn's `TfidfVectorizer` to convert text-based genre tags (e.g., `Action`, `Sci-Fi`) into normalized numerical feature vectors. This weighs the importance of specific genres while penalizing overly common terms.
3. **Cosine Similarity:** Computes the multi-dimensional angle between movie vectors using a dot-product mathematical matrix. A cosine score closer to `1.0` indicates a near-perfect structural match.
4. **Asynchronous UI:** Streamlit dynamically calculates these vector spaces on the fly, rendering the top 5 closest mathematical neighbors to the user's seed movie.

---

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (TF-IDF, Cosine Similarity)
* **Frontend/UI:** Streamlit

---

## 💻 Local Installation & Setup

Want to run this mathematical model on your own machine? Follow these steps:

**1. Clone the repository:**
```bash
git clone [https://github.com/YourUsername/movielens-recommendation-engine.git](https://github.com/YourUsername/movielens-recommendation-engine.git)
cd movielens-recommendation-engine