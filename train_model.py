import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. Load the dataset
# Make sure 'IMDB_cleaned.csv' is in the same folder
print("⏳ Loading dataset...")
df = pd.read_csv('IMDB_cleaned.csv')

# 2. Clean the data
# Remove rows where the review text might be missing/empty
df.dropna(inplace=True)

# 3. Force the Label Mapping (Crucial Step!)
# This ensures 1 is ALWAYS Positive and 0 is ALWAYS Negative
print("⚙️ Mapping labels...")
df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# 4. Prepare X (Reviews) and y (Labels)
X = df['review']
y = df['sentiment']

# 5. Convert Text to Numbers (Vectorization)
print("🔠 Vectorizing text...")
cv = CountVectorizer()
X_vectorized = cv.fit_transform(X)

# 6. Train the Model
# Naive Bayes is excellent for text classification
print("🧠 Training the model...")
model = MultinomialNB()
model.fit(X_vectorized, y)

# 7. TEST THE MODEL IMMEDIATELY
# We test it right here to make sure it works before saving
test_word = ["amazing"]
test_vect = cv.transform(test_word)
prediction = model.predict(test_vect)

print("-" * 30)
if prediction[0] == 1:
    print(f"✅ TEST PASSED: The model correctly predicts 'amazing' as Positive (1).")
else:
    print(f"❌ TEST FAILED: The model predicted 'amazing' as Negative (0). Check your data!")
print("-" * 30)

# 8. Save the Model and Vectorizer
pickle.dump(model, open('sentiment_model.pkl', 'wb'))
pickle.dump(cv, open('vectorizer.pkl', 'wb'))
print("💾 Files 'sentiment_model.pkl' and 'vectorizer.pkl' saved successfully!")