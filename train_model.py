import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
import joblib
from utils import transform_text

# Load dataset
df = pd.read_csv('spam.csv', encoding='latin-1')
df = df.rename(columns={'v1':'target','v2':'text'})
df = df[['target','text']]

# Transform text
df['transformed_text'] = df['text'].apply(transform_text)

# Feature extraction
cv = CountVectorizer()
X = cv.fit_transform(df['transformed_text'])
y = df['target']

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Naive Bayes
mnb = MultinomialNB()
mnb.fit(x_train, y_train)

# Save model and CountVectorizer
joblib.dump(mnb, 'spam_model.pkl')
joblib.dump(cv, 'cv.pkl')

print("✅ Model and vectorizer saved successfully!")
