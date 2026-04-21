#Install required libraries 
#pip install gensim

import gensim.downloader as api
from numpy import dot
from numpy.linalg import norm


print("Loading pretrained Word2Vec model...")
model = api.load("word2vec-google-news-300")   # ~1.6GB
print("Model loaded successfully!")


def cosine_similarity(vec1, vec2):
    return dot(vec1, vec2) / (norm(vec1) * norm(vec2))


word1 = "king"
word2 = "queen"
word3 = "apple"


vec1 = model[word1]
vec2 = model[word2]
vec3 = model[word3]


sim_king_queen = cosine_similarity(vec1, vec2)
sim_king_apple = cosine_similarity(vec1, vec3)

print("\nWord Similarity Demonstration")
print("----------------------------------")
print(f"Similarity between '{word1}' and '{word2}': {sim_king_queen:.4f}")
print(f"Similarity between '{word1}' and '{word3}': {sim_king_apple:.4f}")


target_word = "computer"
N = 5

print(f"\nTop {N} words similar to '{target_word}':")
similar_words = model.most_similar(target_word, topn=N)

for word, score in similar_words:
    print(f"{word} : {score:.4f}")