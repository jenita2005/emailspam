# 📌 SpamShield - Email Spam Detection using Python NLP

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
# You can download 'spam.csv' dataset from Kaggle (SMS Spam Collection)
df = pd.read_csv("spam.csv", encoding='latin-1')[['v1', 'v2']]
df.columns = ['label', 'message']

# Convert labels: spam = 1, ham = 0
df['label'] = df['label'].map({'spam':1, 'ham':0})

#  Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42
)

#  Text Vectorization (TF-IDF)
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

#  Naive Bayes Model
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)
y_pred_nb = nb_model.predict(X_test_tfidf)

print("🔹 Naive Bayes Results:")
print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))

# Logistic Regression Model
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_tfidf, y_train)
y_pred_lr = lr_model.predict(X_test_tfidf)

print("\n🔹 Logistic Regression Results:")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# 6️ Test with Custom Email
sample = ["Congratulations! You won a free lottery. Claim now!", 
          "Hey, are we still meeting for lunch tomorrow?"]

sample_tfidf = vectorizer.transform(sample)
print("\n🔹 Predictions for Sample Emails:")
print(lr_model.predict(sample_tfidf))  # 1 = spam, 0 = ham
# ...existing code...

print("\n🔹 Predictions for Sample Emails:")
for msg, pred in zip(sample, lr_model.predict(sample_tfidf)):
    print(f"'{msg}' => {'spam' if pred == 1 else 'ham'}")
# ...existing code...
