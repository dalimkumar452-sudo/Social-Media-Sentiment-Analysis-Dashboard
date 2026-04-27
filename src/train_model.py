import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from preprocess import clean_text

# 1. Synthetic Dataset for Simulation
raw_data = {
    'text': [
        'I love this product, it is amazing!', 'Worst experience ever, very bad service.',
        'The delivery was okay, nothing special.', 'Absolutely fantastic quality!',
        'I am unhappy with the customer support.', 'It is an average product.',
        'Highly recommended to everyone.', 'The app keeps crashing, very annoying.',
        'I have no opinion on this yet.', 'The best pizza I have ever had!'
    ],
    'sentiment': ['Positive', 'Negative', 'Neutral', 'Positive', 'Negative', 'Neutral', 'Positive', 'Negative', 'Neutral', 'Positive']
}

df = pd.DataFrame(raw_data)
df['clean_text'] = df['text'].apply(clean_text)

# 2. Vectorization (TF-IDF)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])
y = df['sentiment']

# 3. Model Training
model = LogisticRegression()
model.fit(X, y)

# 4. Save the artifacts
joblib.dump(model, 'models/sentiment_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')

print("Success: Model and Vectorizer saved in 'models/' folder!")