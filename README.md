# Hybrid Music Recommendation System

A content-based and filter-enhanced music recommendation system that suggests songs using TF-IDF vectorization and cosine similarity.

The system allows multi-criteria filtering (artist, genre, emotion, release date) and provides an interactive Streamlit web application with artist image integration via API.

---

## Features

- Content-based music recommendation system
- TF-IDF vectorization on combined song features
- Cosine similarity for song matching
- Multi-filter search:
  - Artist
  - Genre
  - Emotion
  - Release Date
- Artist image fetching via external API
- Interactive Streamlit UI

---

## How It Works

1. Load dataset (`light_spotify_dataset.csv`)
2. Normalize text features:
   - song
   - artist
   - genre
   - emotion
   - release date
3. Combine features into a single text field
4. Apply TF-IDF vectorization
5. Compute cosine similarity between songs
6. Apply optional filters before recommendation
7. Return top N similar songs

---

## Recommendation Logic

- Input:
  - Song name (optional)
  - Artist (optional)
  - Genre (optional)
  - Emotion (optional)
  - Release date (optional)

- Process:
  - Filter dataset based on user input
  - Compute similarity on filtered dataset
  - Sort by similarity score
  - Return top matching songs

---

## Artist Image API

Artist images are fetched using Last.fm API:

- Endpoint: `artist.getinfo`
- Returns artist image URL
- Fallback image used if not available

---

## Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Cosine Similarity
- Streamlit
- Requests (API calls)
