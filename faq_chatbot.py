import string
from flask import Flask,render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)


faqs = [
    {"question": "What is your return policy?", "answer": "You can return any item within 30 days."},
    {"question": "Do you offer international shipping?", "answer": "Yes, we ship worldwide."},
    {"question": "How can I track my order?", "answer": "You can track your order using the tracking link sent to your email."},
    {"question": "What payment methods are accepted?", "answer": "We accept credit cards, debit cards, and PayPal."}
]

stop_words = set([
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "they", "them",
    "is", "are", "am", "the", "a", "an", "and", "or", "in", "on", "at", "to", "for", "of", "with", "can"
])

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)




faq_questions = [preprocess(faq['question']) for faq in faqs]
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(faq_questions)

SIMILARITY_THRESHOLD = 0.25

def get_answer(user_question):
    user_question_proc = preprocess(user_question)
    if not user_question_proc.strip():
        return "Please type a question."
    user_vec = vectorizer.transform([user_question_proc])
    similarity = cosine_similarity(user_vec, faq_vectors)[0]
    index = int(similarity.argmax())
    best_score = float(similarity[index])
    if best_score < SIMILARITY_THRESHOLD:
        return "Sorry, I don't understand. Please rephrase or ask a different question."
    return faqs[index]['answer']


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True)
    user_text = data.get("message", "")
    answer = get_answer(user_text)
    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(debug=True)
