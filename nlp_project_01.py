
#-------------------------------------------------------------------------
# TEXT PREPROCESSINGG...
#-------------------------------------------------------------------------


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("train.txt", sep=";", header=None, names = ['text','emotion'])
#print(df.head())
#print(df.isnull().sum())
unique_emotions = df['emotion'].unique()
emotion_numbers = {}
i = 0
for emo in unique_emotions:
    emotion_numbers[emo] = i
    i+=1

df['emotion'] = df['emotion'].map(emotion_numbers)
df['text'] = df['text'].apply(lambda X : X.lower())
import string
def remove_punc(txt):
    return txt.translate(str.maketrans('','',string.punctuation))
df['text'] = df['text'].apply(remove_punc)

def remove_numbers(txt):
    new = ""
    for i in txt:
        if not i.isdigit():
            new = new+i
    return new

df['text'] = df['text'].apply(remove_numbers)

def remove_emojis(txt):
    new = ""
    for i in txt:
        if i.isascii():
            new = new+i
    return new
df['text'] = df['text'].apply(remove_emojis)



import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize 
#nltk.download('punkt')
#nltk.download('stopwords')


stop_words = set(stopwords.words('english'))
stop_words.discard('not')
stop_words.discard('no')
stop_words.discard('nor')
stop_words.discard('never')

def handle_negation(words):
    out, i = [], 0
    while i < len(words):
        if words[i] in ("not", "no", "never") and i + 1 < len(words):
            out.append(words[i] + "_" + words[i + 1])
            i += 2
        else:
            out.append(words[i])
            i += 1
    return out

def remove(txt):
    words = word_tokenize(txt)
    cleaned = []
    for i in words:
        if not i in stop_words:
            cleaned.append(i)
    return ' '.join(cleaned)

df['text'] = df['text'].apply(remove)
#print(df.loc[1]['text'])



#--------------------------
# ENDDDD....
#--------------------------


from sklearn.feature_extraction.text  import CountVectorizer

document = [
    "I love pizza",
    "Pizza is the best",
    "I love pasta",
    "Pasta is great"
]

vectorizer = CountVectorizer(ngram_range=(1,2))  

X = vectorizer.fit_transform(document)

#print("Vocabulary :", vectorizer.get_feature_names_out())
#print("\nBow Matrix : \n", X.toarray())

from sklearn.feature_extraction.text  import TfidfVectorizer

document = [
    "I love pizza",
    "Pizza is the best",
    "I love pasta",
    "Pasta is great"
]

vectorizer = TfidfVectorizer()  

X = vectorizer.fit_transform(document)

#print("Vocabulary :", vectorizer.get_feature_names_out())
#print("\nBow Matrix : \n", X.toarray())

#print(df.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(df['text'], df['emotion'], test_size=0.20, random_state=42)

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
bow_vectorizer = CountVectorizer()
X_train_bow = bow_vectorizer.fit_transform(X_train)
X_test_bow = bow_vectorizer.transform(X_test)
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

nb_model = MultinomialNB()
nb_model.fit(X_train_bow,y_train)
pred_bow = nb_model.predict(X_test_bow)
#print(accuracy_score(y_test,pred_bow))
#print(pred_bow)
#print(y_test)

tfidf_vectorizer = TfidfVectorizer()
tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

nb2_model = MultinomialNB()
nb2_model.fit(X_train_tfidf,y_train)
y_pred = nb2_model.predict(X_test_tfidf)
#print(accuracy_score(y_test,y_pred))


from sklearn.linear_model import LogisticRegression
logistic_model = LogisticRegression(max_iter=1000, class_weight="balanced")
logistic_model.fit(X_train_tfidf,y_train)
log_pred = logistic_model.predict(X_test_tfidf)
#print(accuracy_score(y_test,log_pred))



import joblib

# Save Logistic Regression model
joblib.dump(logistic_model, "emotion_model.pkl")

# Save TF-IDF vectorizer
joblib.dump(tfidf_vectorizer, "tfidf_vectorizer.pkl")

# Save emotion mapping
joblib.dump(emotion_numbers, "emotion_mapping.pkl")

print("All pickle files created successfully!")


