import numpy as np
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="SMS Spam Detector: RNN vs LSTM", page_icon="📩")

@st.cache_resource
def load_models():
    rnn = tf.keras.models.load_model("spam_rnn.keras")
    lstm = tf.keras.models.load_model("spam_lstm.keras")
    return rnn, lstm

rnn_model, lstm_model = load_models()

def spam_score(model, text):
    x = tf.constant([[text]])
    return float(model.predict(x, verbose=0)[0][0])

EXAMPLES = {
    "Spam example 1": "Congratulations! You have won a free iPhone. Click here to claim your prize now",
    "Spam example 2": "URGENT! Your account is suspended. Call 0800 555 1234 to claim 1000 cash reward",
    "Normal example": "Hey, are we still meeting at the library at 5 pm today?",
}

st.title("📩 SMS Spam Detector")
st.write("SimpleRNN and LSTM compared on the UCI SMS Spam Collection (5,574 messages).")

if "msg" not in st.session_state:
    st.session_state.msg = ""

cols = st.columns(len(EXAMPLES))
for col, (label, text) in zip(cols, EXAMPLES.items()):
    if col.button(label, use_container_width=True):
        st.session_state.msg = text

message = st.text_area("Type or paste an SMS message (English):", key="msg", height=130)

if st.button("Check message", type="primary"):
    if not any(ch.isalnum() for ch in message):
        st.warning("Please enter a message with some words in it.")
    else:
        r = spam_score(rnn_model, message)
        l = spam_score(lstm_model, message)
        c1, c2 = st.columns(2)
        for col, name, p in [(c1, "SimpleRNN", r), (c2, "LSTM", l)]:
            with col:
                st.subheader(name)
                st.metric("Prediction", "🚫 SPAM" if p > 0.5 else "✅ Not spam")
                st.progress(min(max(p, 0.0), 1.0))
                st.caption(f"Spam score: {p:.3f}")

st.divider()
st.caption("Test set results: SimpleRNN F1 = 0.932 | LSTM F1 = 0.950 (spam class)")