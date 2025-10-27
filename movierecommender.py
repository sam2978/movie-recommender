import pandas as pd #lets us work with data in tables
from sklearn.feature_extraction.text import TfidfVectorizer #converts text into numbers so we can compare movies
from sklearn.metrics.pairwise import cosine_similarity #measure how similar movies are based on the numbers from above library

#load dataset
movies = pd.read_csv("movies.csv")


#fill empty genres with empty string, stops program from breaking
for col in ['genres', 'director_name', 'actor_1_name', 'plot_keywords', 'content_rating']:
    movies[col] = movies[col].fillna("")

movies['combined_features'] = (
    movies['genres'] + " " +
    movies['director_name'] + " " +
    movies['actor_1_name'] + " " +
    movies['plot_keywords'] + " " +
    movies['content_rating']
)
#above line makes it so that each row gets a string such as "Action Adventure Sci-Fi Christopher Nolan Christian Bale", instead of just action adventure

# TF-IDF vectorization
vectorizer = TfidfVectorizer(stop_words="english") #stops words such as "the" or "and" from affecting the similarity score
feature_matrix = vectorizer.fit_transform(movies['combined_features']) #turns the features text into numbers in a matrix

cosine_sim = cosine_similarity(feature_matrix, feature_matrix) #this treats each movie as if it was a point in a space (using the numbers) and shows you ones that are similar based on it

# Recommendation function
def recommend(title, n=5):
    idx = movies[movies['movie_title'] == title].index[0] #find row of movie
    scores = list(enumerate(cosine_sim[idx])) #gets and pairs similarity scores between movies
    scores = sorted(scores, key=lambda x: x[1], reverse=True) #sorts from most to least similar (lambda x : x[1] sorts by the second item which is the similarity score) and reverse displays it from highest to lowest so most similar comes first
    top = [(movies.iloc[i[0]]['movie_title'].strip(), movies.iloc[i[0]]['director_name'].strip(), str(movies.iloc[i[0]]['imdb_score'])) for i in scores[1:n+1]] #end part skips straight to 1(0 is original movie) first part fetches movie title
    return top

print(recommend("Alien ", 5))