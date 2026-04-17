import requests
import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


songs = pd.read_csv("light_spotify_dataset.csv")

# features
songs['artist']= songs['artist'].astype(str).str.lower().str.strip()
songs['emotion']= songs['emotion'].astype(str).str.lower().str.strip()
songs['song']= songs['song'].astype(str).str.lower().str.strip()
songs['Genre']= songs['Genre'].astype(str).str.lower().str.strip()
songs['Release Date']= songs['Release Date'].astype(str).str.lower().str.strip()

songs['features'] = (songs['song'] + ' ' + 
                     songs['artist'] + ' ' + 
                     songs['emotion'] + ' ' + 
                     songs['Genre'] + ' ' + 
                     songs['Release Date']
)

def rec(song, artist=None, genre=None, release_date=None, emotion=None, n=30):
    
    df = songs.copy()
    
    # Filtering
    if artist:
        df = df[df["artist"] == artist]
    if genre:
        df = df[df["Genre"] == genre]
    if release_date:
        df = df[df["Release Date"] == release_date]
    if emotion:
        df = df[df["emotion"] == emotion]
    # choose one of these features year/genre/artist/emotion or more
    if not song or song == "":
        return list(zip(df["song"], df["artist"]))[:n]

    # recompute similarity only on filtered data
    idx = df[df['song'] == song].index

    if len(idx) == 0:
        return []

    idx = idx[0]
    
    # Remove words like and, and, .......
    tfidf_filtered = TfidfVectorizer(stop_words="english")
    
    # fit for learning words like action, comedy
    # transform for tansforming to vector
    tfidf_matrix = tfidf_filtered.fit_transform(df['features'])
    
    #  find the similarity
    sim = cosine_similarity(tfidf_matrix[idx], tfidf_matrix)[0]

    matches = list(enumerate(sim))
    
    # sor from the biggest to the smallest
    matches = sorted(matches, key=lambda x: x[1], reverse=True)[:n]

    result = []
    for i, _ in matches:
        row = df.iloc[i]
        result.append((row['song'], row['artist']))

    return result

#-------------------------
#  getting Songs poster
#-------------------------

# Api key
API_KEY = "API_Key"

def get_poster(artist):
    
    url = f"http://ws.audioscrobbler.com/2.0/?method=artist.getinfo&artist={artist}&api_key={API_KEY}&format=json"
    
    data = requests.get(url).json()

    try:
        image_list = data["artist"]["image"]
        return image_list[-1]["#text"]  
    except:
        return "https://via.placeholder.com/300"
    

#----------------------
# UI
#---------------------- 

songs_list =  [""] + list(songs['song'].unique())
artist_list = [""] + list(songs["artist"].unique())
genre_list = [""] + list(songs["Genre"].unique())
release_date_list = [""] + list(songs["Release Date"].unique())
emotion_list = [""] + list(songs["emotion"].unique())

st.title("Song Recommendation")



song_name = st.selectbox("Song Name", songs_list)
if song_name:
    filt = [s for s in songs_list if song_name.lower() in s.lower()]
else:
    filt = songs_list[:20]
    
col1,col2 = st.columns(2)
with col1:
    artist = st.selectbox("Artist", artist_list)
    if artist:
        filt1 = [s for s in artist_list if artist.lower() in s.lower()]
    else:
        filt1 = artist_list[:20]
with col2:
    genre = st.selectbox("Genre", genre_list)
    if genre:
        filt2 = [s for s in genre_list if genre.lower() in s.lower()]
    else:
        filt2 = genre_list[:20]
col3,col4 = st.columns(2)
with col3:
    release_date = st.selectbox("Release Date", release_date_list)
    if release_date:
        filt3 = [s for s in release_date_list if release_date.lower() in s.lower()]
    else:
        filt3 = release_date_list[:20]
with col4:
    emotion = st.selectbox("Emotion", emotion_list)
    if emotion:
        filt4 = [s for s in emotion_list if emotion.lower() in s.lower()]
    else:
        filt4 = emotion_list[:20]
    
if st.button("Songs_Recommend"):
    action = rec(song_name, artist, genre, release_date, emotion)
    if len(action) == 0 or song_name == "" and artist == ""and  genre == "" and release_date == "" and emotion == "":
        st.error("Song not found!")
    else:
        st.success("Recommendations")
        cols = st.columns(3)
        for i, (so_name, so_artist) in enumerate(action):
            with cols[i % 3]:
                st.image(get_poster(so_artist), use_container_width= True)
                st.write(so_name)
   
   