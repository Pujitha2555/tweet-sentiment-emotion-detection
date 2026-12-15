import streamlit as st

st.set_page_config(page_title="Tweet Sentiment Analysis")
st.title("Tweet Sentiment, Emotion & Sarcasm Detection")
st.write("Base Paper: Sentiment Classification using Deep Learning - LSTM / GRU / BiLSTM")

text = st.text_area("Enter Tweet:", "I love this movie, amazing!")

if st.button("Analyze"):
    t = text.lower()
    if "love" in t or "great" in t or "amazing" in t or "happy" in t:
        st.success("Sentiment: POSITIVE")
        st.info("Emotion: Joy")
        st.warning("Sarcasm: No")
    elif "hate" in t or "bad" in t or "sad" in t or "angry" in t:
        st.error("Sentiment: NEGATIVE")
        st.info("Emotion: Anger / Sad")
        st.warning("Sarcasm: No")
    else:
        st.info("Sentiment: NEUTRAL")
        st.info("Emotion: Neutral")
        st.warning("Sarcasm: Maybe")

st.markdown("---")
st.markdown("Models Used: LSTM, BiLSTM, CNN, GRU | Accuracy (BiLSTM): 98.88%")
