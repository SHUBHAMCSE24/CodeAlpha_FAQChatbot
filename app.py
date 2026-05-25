import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from datetime import datetime

nltk.download('punkt')

st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
    color: white;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #00FFFF;
}

.subtitle {
    text-align: center;
    color: #A0AEC0;
    margin-bottom: 30px;
}

.chat-user {
    background: #2563EB;
    padding: 12px;
    border-radius: 15px;
    margin: 10px 0;
    text-align: right;
    color: white;
}

.chat-bot {
    background: #1F2937;
    padding: 12px;
    border-radius: 15px;
    margin: 10px 0;
    text-align: left;
    color: white;
}

.footer {
    text-align: center;
    color: gray;
    margin-top: 40px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🤖 AI FAQ Chatbot</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="subtitle">Ask questions related to AI, Python, Machine Learning, NLP and more.</div>',
    unsafe_allow_html=True
)

faq_questions = []
faq_answers = []

with open("faqs.txt", "r", encoding="utf-8") as file:
    lines = file.readlines()

for line in lines:
    question, answer = line.strip().split("|")
    faq_questions.append(question)
    faq_answers.append(answer)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.chat_input("Type your question here...")

if user_input:

    all_texts = faq_questions + [user_input]

    vectorizer = CountVectorizer().fit_transform(all_texts)

    similarity = cosine_similarity(vectorizer[-1], vectorizer[:-1])

    best_match_index = similarity.argmax()

    confidence_score = similarity[0][best_match_index]

    if confidence_score < 0.2:
        response = "😕 Sorry, I don't know the answer to that question."
    else:
        response = faq_answers[best_match_index]

    current_time = datetime.now().strftime("%H:%M")

    st.session_state.chat_history.append(
        ("user", user_input, current_time)
    )

    st.session_state.chat_history.append(
        ("bot", response, current_time)
    )

for sender, message, time in st.session_state.chat_history:

    if sender == "user":
        st.markdown(f"""
        <div class="chat-user">
            🧑 You<br>
            {message}
            <br><small>{time}</small>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown(f"""
        <div class="chat-bot">
            🤖 Bot<br>
            {message}
            <br><small>{time}</small>
        </div>
        """, unsafe_allow_html=True)

with st.sidebar:

    st.header("📌 About Project")

    st.write("""
    This AI chatbot answers FAQs using:
    
    - NLP
    - Cosine Similarity
    - Scikit-learn
    - Streamlit
    
    Created for CodeAlpha AI Internship.
    """)

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

st.markdown(
    '<div class="footer">Made with ❤️ using Python & Streamlit</div>',
    unsafe_allow_html=True
)