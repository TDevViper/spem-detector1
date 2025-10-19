import nltk
import string
from nltk.corpus import stopwords

nltk.download('punkt')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

def transform_text(text):
    """
    Lowercase, tokenize, remove punctuation & stopwords
    """
    text = text.lower()
    words = nltk.word_tokenize(text)
    return " ".join([w for w in words if w.isalnum() and w not in string.punctuation and w not in stop_words])
