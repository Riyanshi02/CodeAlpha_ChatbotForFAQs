import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(pkg, quiet=True)

# ---------- 1. FAQ DATA (question, answer) ----------
FAQS = [
    ("How do I track my order?", "Go to 'My Orders' in your account and click 'Track Package' to see real-time shipping status."),
    ("What is your return policy?", "You can return any book within 30 days of delivery for a full refund, as long as it's in original condition."),
    ("How long does shipping take?", "Standard shipping takes 3-5 business days. Express shipping delivers in 1-2 business days."),
    ("Do you ship internationally?", "Yes, we ship to over 50 countries. International delivery typically takes 7-14 business days."),
    ("How can I cancel my order?", "You can cancel an order within 1 hour of placing it from the 'My Orders' page, before it ships."),
    ("What payment methods do you accept?", "We accept credit/debit cards, PayPal, Apple Pay, and Google Pay."),
    ("How do I reset my password?", "Click 'Forgot Password' on the login page and follow the link sent to your registered email."),
    ("Can I change my shipping address?", "Yes, update it under 'Account Settings > Addresses' before your order ships."),
    ("Do you offer discounts for bulk orders?", "Yes, orders of 10+ books qualify for a 15% bulk discount automatically at checkout."),
    ("How do I contact customer support?", "Email support@bookstore.com or use the live chat icon in the bottom right corner, available 9am-9pm daily."),
    ("Are e-books available?", "Yes, most titles are available as e-books compatible with Kindle, EPUB, and PDF formats."),
    ("What if my book arrives damaged?", "Contact support with a photo of the damage within 7 days for a free replacement or refund."),
]

# ---------- 2. PREPROCESSING ----------
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess(text: str) -> str:
    tokens = word_tokenize(text.lower())
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t.isalpha() and t not in stop_words]
    return " ".join(tokens)

questions = [q for q, _ in FAQS]
answers = [a for _, a in FAQS]
cleaned_questions = [preprocess(q) for q in questions]

# ---------- 3. VECTORIZE (TF-IDF) ----------
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(cleaned_questions)

# ---------- 4. MATCHING ----------
def get_best_answer(user_query: str, threshold: float = 0.1) -> str:
    cleaned = preprocess(user_query)
    if not cleaned:
        return "Sorry, I didn't understand that. Could you rephrase your question?"
    user_vec = vectorizer.transform([cleaned])
    sims = cosine_similarity(user_vec, faq_vectors)[0]
    best_idx = sims.argmax()
    if sims[best_idx] < threshold:
        return "I'm not sure about that. Could you rephrase, or contact support@bookstore.com for help?"
    return answers[best_idx]

# ---------- 5. CLI CHAT LOOP ----------
def main():
    print("📚 Bookstore FAQ Chatbot — ask me about orders, shipping, returns, payments, etc.")
    print()
    print("(type 'quit' or 'exit' to stop)\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            print("Bot: Goodbye! 👋")
            break
        if not user_input:
            continue
        print(f"Bot: {get_best_answer(user_input)}\n")

if __name__ == "__main__":
    main()