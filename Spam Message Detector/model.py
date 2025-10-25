# model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import pickle

# 1️⃣ Load data
data = pd.read_csv("spam.csv", encoding='latin-1')[['v1', 'v2']]
data.columns = ['label', 'message']

# 2️⃣ Convert labels to numbers
data['label_num'] = data['label'].map({'ham': 0, 'spam': 1})

# 3️⃣ Split data into train/test
X_train, X_test, y_train, y_test = train_test_split(data['message'], data['label_num'], test_size=0.2, random_state=42)

# 4️⃣ Convert text to numeric (TF-IDF)
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5️⃣ Train model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# 6️⃣ Check accuracy
y_pred = model.predict(X_test_tfidf)
print("✅ Model Accuracy:", accuracy_score(y_test, y_pred))

# 7️⃣ Save model & vectorizer
pickle.dump(model, open('spam_model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))
print("🎉 Model and Vectorizer Saved!")
