from flask import Flask, render_template, request
import fitz  # PyMuPDF
import nltk
import re
from sentence_transformers import SentenceTransformer, util

# Download stopwords and tokenizers
nltk.download('punkt')
nltk.download('punkt_tab')  # fix for newer NLTK versions
nltk.download('stopwords')
stopwords = set(nltk.corpus.stopwords.words('english'))


app = Flask(__name__)

# Load BERT model
bert_model = SentenceTransformer('all-MiniLM-L6-v2')

# Load skills from file
def load_skills():
    with open("skills.txt", "r", encoding="utf-8") as f:
        skills = [line.strip().lower() for line in f if line.strip()]
    return skills

# Extract text from PDF
def extract_text_from_pdf(file_path):
    text = ""
    pdf = fitz.open(file_path)
    for page in pdf:
        text += page.get_text()
    return text

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in stopwords]
    return " ".join(tokens)

# Calculate similarity
def get_similarity_score(text1, text2):
    emb1 = bert_model.encode(text1, convert_to_tensor=True)
    emb2 = bert_model.encode(text2, convert_to_tensor=True)
    return util.pytorch_cos_sim(emb1, emb2).item()

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        resume_file = request.files["resume"]

        if not resume_file:
            return render_template("index.html", error="Please upload your CV.")

        # Save uploaded file temporarily
        file_path = "temp_cv.pdf"
        resume_file.save(file_path)

        # Extract resume text
        resume_text = extract_text_from_pdf(file_path)
        resume_clean = clean_text(resume_text)

        # Load skills from file
        skills_list = load_skills()
        skills_text = " ".join(skills_list)

        # Calculate similarity
        score = get_similarity_score(resume_clean, skills_text)
        percentage = round(score * 100, 2)

        # Count matching skills
        matched_skills = [skill for skill in skills_list if skill in resume_clean]
        missing_skills = set(skills_list) - set(matched_skills)

        return render_template("index.html", 
                               percentage=percentage,
                               matched=matched_skills,
                               missing=missing_skills)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
