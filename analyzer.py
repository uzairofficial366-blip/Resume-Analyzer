# analyzer.py
import fitz
import docx
import re
import nltk
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer, util

# Download stopwords once
nltk.download('punkt')
nltk.download('stopwords')
stopwords = set(nltk.corpus.stopwords.words('english'))

# Load BERT model
bert_model = SentenceTransformer('all-MiniLM-L6-v2')

def extract_text_from_pdf(file_path):
    text = ""
    pdf = fitz.open(file_path)
    for page in pdf:
        text += page.get_text()
    return text

def extract_text_from_docx(file_path):
    doc = docx.Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs])

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in stopwords]
    return " ".join(tokens)

def get_similarity_score(resume_text, job_text):
    emb1 = bert_model.encode(resume_text, convert_to_tensor=True)
    emb2 = bert_model.encode(job_text, convert_to_tensor=True)
    return util.pytorch_cos_sim(emb1, emb2).item()

def extract_keywords(text, vectorizer=None):
    if not vectorizer:
        vectorizer = TfidfVectorizer(stop_words='english', max_features=50)
        vectorizer.fit([text])
    features = vectorizer.get_feature_names_out()
    return features, vectorizer
