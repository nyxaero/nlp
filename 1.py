import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
     
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
#nltk.download('punkt_tab', quiet=True)
     
text1 = "Wednesday Addams joins Nevermore Academy, a school for outcasts with unusual abilities." 
text2 = "She investigates a series of mysterious attacks in the nearby town while uncovering secrets about her family’s past. With her sharp intelligence and dark humor, she solves clues that even the local police struggle to understand."

sentences1 = sent_tokenize(text1)
sentences2 = sent_tokenize(text2)

print("Tokenized Sentence 1 :")
print(sentences1)
print("Tokenized Sentence 2 :")
print(sentences2)

words1 = word_tokenize(text1)
words2 = word_tokenize(text2)

print("Tokenized Words 1 :")
print(words1)
print("Tokenized Words 2 :")
print(words2)

stop_words = set(stopwords.words('english'))
len(stop_words)
filtered_words1 = []
for word in words1:
    if word.lower() not in stop_words:
        filtered_words1.append(word)
print("After STOP WORDS REMOVAL:")
print(filtered_words1)

stemmer = PorterStemmer()
stemmed_words1 = []
for word in filtered_words1:
    stemmed_words1.append(stemmer.stem(word))
print("Stemming:")
print(stemmed_words1)

lemmatizer = WordNetLemmatizer()
lemmatized_words1 = []
for word in filtered_words1:
    lemmatized_words1.append(lemmatizer.lemmatize(word))
print("Lemmatization:")
print(lemmatized_words1)