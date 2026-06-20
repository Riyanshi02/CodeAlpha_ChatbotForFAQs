# 💬 AI Mini Projects – Code Alpha Internship

## Task 2: FAQ Answer Bot

This repository contains an AI-focused Python project built during my internship with Code Alpha. It's a beginner-friendly chatbot that explores natural language processing and text similarity matching.

## ✅ Project Included

### 💬 Task 2: FAQ Answer Bot

- Matches user questions to predefined FAQs
- Uses text preprocessing (tokenization, stopword removal, lemmatization) and **cosine similarity** to find the closest matching question
- Replies with the most relevant answer, or a fallback if nothing matches well
- Built using Python, **NLTK**, and **scikit-learn**
- Simple command-line chat interface

## 📂 File Structure

```
task2-faq-answer-bot/
├── faq_chatbot.py
├── requirements.txt
└── README.md
```

## 🚀 How to Run

Make sure you have **Python 3.8+** installed.

**1. Clone this repo**
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

**2. Install required libraries**
```bash
pip install -r requirements.txt
```
> NLTK data (tokenizer, stopwords, lemmatizer corpus) downloads
> automatically the first time you run the script — no manual step needed.

**3. Run**
```bash
python faq_chatbot.py
```

Type a question at the `You:` prompt and the bot replies with the best-matching FAQ answer. Type `quit` or `exit` to stop.

```
You: How do I track my package?
Bot: Go to 'My Orders' in your account and click 'Track Package' to see real-time shipping status.
```
