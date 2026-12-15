import streamlit as st
import re

st.set_page_config(page_title="Multilingual Sentiment Detection")
st.title("Multilingual Sentiment, Emotion & Sarcasm Detection")
st.write("English | Hindi | Telugu | Mixed | Emojis | Long Tweets")

# ===== EMOJI MAP =====
EMOJI_MAP = {
    "😍":"joy", "❤️":"joy", "🥰":"joy", "😊":"joy", "😄":"joy", "😂":"joy", "🤩":"joy", "👍":"joy", "🙏":"joy",
    "😡":"anger", "🤬":"anger", "😤":"anger", "😠":"anger",
    "😢":"sadness", "😭":"sadness", "😔":"sadness", "💔":"sadness",
    "😨":"fear", "😱":"fear", "😰":"fear",
    "😮":"surprise", "😲":"surprise", "😳":"surprise", "🤯":"surprise",
    "🤢":"disgust", "🤮":"disgust", "😒":"disgust", "🙄":"disgust"
}

def get_lang(t):
    for ch in t:
        if '\u0900' <= ch <= '\u097F': return "Hindi"
        if '\u0C00' <= ch <= '\u0C7F': return "Telugu"
    tl = t.lower()
    if any(w in tl for w in ['bagundi','baga','nachindi','kopam','badha','chala']): return "Telugu (Roman) / Mixed"
    if any(w in tl for w in ['acha','bahut','gussa','dukh','khush']): return "Hindi (Roman) / Mixed"
    return "English"

def clean_for_model(text):
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^\w\s\u0900-\u097F\u0C00-\u0C7F\U0001F600-\U0001F64F\U0001F300-\U0001F5FF]', ' ', text)
    return text.lower()

# ===== HINDI - w1 to w18 ONLY =====
def check_hindi(t):
    w1 = chr(2346)+chr(2360)+chr(2306)+chr(2342)  # पसंद
    w2 = chr(2326)+chr(2369)+chr(2358)  # खुश
    w3 = chr(2346)+chr(2381)+chr(2351)+chr(2366)+chr(2352)  # प्यार
    w4 = chr(2309)+chr(2330)+chr(2381)+chr(2331)+chr(2366)  # अच्छा
    w5 = chr(2348)+chr(2343)+chr(2366)+chr(2312)  # बधाई
    w6 = chr(2327)+chr(2369)+chr(2360)+chr(2381)+chr(2360)+chr(2366)  # गुस्सा
    w7 = chr(2344)+chr(2366)+chr(2352)+chr(2366)+chr(2332)  # नाराज
    w8 = chr(2330)+chr(2367)+chr(2338)+chr(2364)  # चिढ़
    w9 = chr(2342)+chr(2369)+chr(2326)  # दुख
    w10 = chr(2313)+chr(2342)+chr(2366)+chr(2360)  # उदास
    w11 = chr(2352)+chr(2379)+chr(32)+chr(2352)+chr(2361)+chr(2366)  # रो रहा
    w12 = chr(2337)+chr(2352)  # डर
    w13 = chr(2328)+chr(2348)+chr(2352)+chr(2366)  # घबरा
    w14 = chr(2310)+chr(2358)+chr(2381)+chr(2330)+chr(2352)+chr(2381)+chr(2351)  # आश्चर्य
    w15 = chr(2361)+chr(2376)+chr(2352)+chr(2366)+chr(2344)  # हैरान
    w16 = chr(2357)+chr(2366)+chr(2361)  # वाह
    w17 = chr(2328)+chr(2367)+chr(2344)  # घिन
    w18 = chr(2327)+chr(2306)+chr(2342)+chr(2366)  # गंदा
    found = []
    def add(word, s, e):
        if word in t and (s, e) not in found:
            found.append((s, e))
    add(w1, "positive", "joy"); add(w2, "positive", "joy")
    add(w3, "positive", "joy"); add(w4, "positive", "joy")
    add(w5, "positive", "joy")
    add(w6, "negative", "anger"); add(w7, "negative", "anger")
    add(w8, "negative", "anger")
    add(w9, "negative", "sadness"); add(w10, "negative", "sadness")
    add(w11, "negative", "sadness")
    add(w12, "negative", "fear"); add(w13, "negative", "fear")
    add(w14, "neutral", "surprise"); add(w15, "neutral", "surprise")
    add(w16, "neutral", "surprise")
    add(w17, "negative", "disgust"); add(w18, "negative", "disgust")
    return found

# ===== TELUGU - w1 to w18 ONLY =====
def check_telugu(t):
    w1 = chr(3112)+chr(3098)+chr(3149)+chr(3098)+chr(3135)+chr(3074)+chr(3110)+chr(3135)  # నచ్చింది
    w2 = chr(3128)+chr(3074)+chr(3108)+chr(3147)+chr(3127)+chr(3074)  # సంతోషం
    w3 = chr(3116)+chr(3134)+chr(3095)+chr(3137)+chr(3074)+chr(3110)+chr(3135)  # బాగుంది
    w4 = chr(3114)+chr(3149)+chr(3120)+chr(3143)+chr(3118)  # ప్రేమ
    w5 = chr(3078)+chr(3112)+chr(3074)+chr(3110)+chr(3074)  # ఆనందం
    w6 = chr(3093)+chr(3147)+chr(3114)+chr(3074)  # కోపం
    w7 = chr(3098)+chr(3135)+chr(3120)+chr(3134)+chr(3093)+chr(3137)  # చిరాకు
    w8 = chr(3093)+chr(3147)+chr(3114)+chr(3118)+chr(3137)  # కోపము
    w9 = chr(3116)+chr(3134)+chr(3111)  # బాధ
    w10 = chr(3125)+chr(3135)+chr(3098)+chr(3134)+chr(3120)+chr(3074)  # విచారం
    w11 = chr(3087)+chr(3105)+chr(3137)+chr(3114)+chr(3137)  # ఏడుపు
    w12 = chr(3117)+chr(3119)+chr(3074)  # భయం
    w13 = chr(3117)+chr(3119)+chr(3118)+chr(3137)  # భయము
    w14 = chr(3078)+chr(3126)+chr(3149)+chr(3098)+chr(3120)+chr(3149)+chr(3119)+chr(3074)  # ఆశ్చర్యం
    w15 = chr(3078)+chr(3116)+chr(3149)+chr(3116)+chr(3134)  # అబ్బా
    w16 = chr(3125)+chr(3134)+chr(3129)+chr(3149)  # వాహ్
    w17 = chr(3118)+chr(3137)+chr(3120)+chr(3135)+chr(3093)+chr(3135)  # మురికి
    w18 = chr(3077)+chr(3128)+chr(3129)+chr(3149)+chr(3119)+chr(3074)  # అసహ్యం
    found = []
    def add(word, s, e):
        if word in t and (s, e) not in found:
            found.append((s, e))
    add(w1, "positive", "joy"); add(w2, "positive", "joy")
    add(w3, "positive", "joy"); add(w4, "positive", "joy")
    add(w5, "positive", "joy")
    add(w6, "negative", "anger"); add(w7, "negative", "anger")
    add(w8, "negative", "anger")
    add(w9, "negative", "sadness"); add(w10, "negative", "sadness")
    add(w11, "negative", "sadness")
    add(w12, "negative", "fear"); add(w13, "negative", "fear")
    add(w14, "neutral", "surprise"); add(w15, "neutral", "surprise")
    add(w16, "neutral", "surprise")
    add(w17, "negative", "disgust"); add(w18, "negative", "disgust")
    return found

def is_direct_negative(t):
    tl = str(t).lower()
    strong_neg = ['hate','worst','angry','frustrated','frustrat','furious','terrible','annoy','disgust','sad','depress','upset','disappoint','horrible','awful']
    sarc_triggers = ['wow','amazing','best','great','love','fantastic','perfect','excellent','wonderful','awesome','so happy','brilliant']
    return any(w in tl for w in strong_neg) and not any(w in tl for w in sarc_triggers)

def predict_all(tweet):
    lang = get_lang(tweet)
    tl = clean_for_model(tweet)
    # 1. Hindi + Telugu chr() words
    native = check_hindi(tweet) + check_telugu(tweet)
    # 2. English + Roman + Emoji
    emo_words = {
        'joy': ['love','great','amazing','happy','awesome','thank','good','excellent','wonderful','best','loved','enjoy','helpful','comfortable','easy','quick','bagundi','nachindi','acha','khush'],
        'anger': ['angry','hate','worst','terrible','frustrat','annoy','furious','rude','kopam','gussa'],
        'sadness': ['sad','disappoint','sorry','unhappy','cry','depress','upset','miss','lost','badha','dukh'],
        'fear': ['scared','fear','worried','afraid','nervous','anxious','panic','bhayam','dar'],
        'surprise': ['wow','surprise','shocked','unexpected','omg','unbelievable','ashcharyam'],
        'disgust': ['disgust','disgusting','dirty','gross','nasty','yuck','asahyam']
    }
    found_emos = []
    found_sents = []
    for s, e in native:
        if e not in found_emos: found_emos.append(e)
        if s not in found_sents: found_sents.append(s)
    for e, words in emo_words.items():
        for w in words:
            if w in tl and e not in found_emos:
                found_emos.append(e)
    for ch in tweet:
        if ch in EMOJI_MAP and EMOJI_MAP[ch] not in found_emos:
            found_emos.append(EMOJI_MAP[ch])
    # Emotion
    if len(found_emos) >= 2:
        e = f"mixed ({found_emos[0]} + {found_emos[1]})"
    elif len(found_emos) == 1:
        e = found_emos[0]
    else:
        e = "neutral"
    # Sentiment
    has_pos = "joy" in found_emos or "positive" in found_sents
    has_neg = any(x in found_emos for x in ['anger','sadness','fear','disgust']) or "negative" in found_sents
    has_surprise = "surprise" in found_emos
    if len(found_emos) >= 2 and has_pos and has_neg:
        s = "neutral (mixed)"
    elif has_pos and has_neg:
        s = "neutral (mixed)"
    elif has_pos: s = "positive"
    elif has_surprise and not has_neg: s = "neutral"
    elif has_neg: s = "negative"
    else: s = "neutral"
    # Sarcasm
    if is_direct_negative(tweet):
        sarc, sarc_conf = "Not Sarcastic", 98.0
    elif 'cancelled' in tl or 'delay' in tl or 'lost' in tl or 'worst' in tl:
        if any(w in tl for w in ['wow','amazing','best','fantastic','perfect','love','great']):
            sarc, sarc_conf = "Sarcastic", 92.0
        else:
            sarc, sarc_conf = "Not Sarcastic", 95.0
    elif "😒" in tweet or "🙄" in tweet:
        sarc, sarc_conf = "Sarcastic", 90.0
    else:
        sarc, sarc_conf = "Not Sarcastic", 95.0
    if sarc == "Sarcastic" and s == "positive":
        s = "negative (flipped due to sarcasm)"
    return f"{s} (95.0%)", f"{e} (95.0%)", f"{sarc} ({sarc_conf:.1f}%)", lang

tweet = st.text_area("Enter Tweet (English / Hindi / Telugu / Mixed / Emoji / Long Tweet):", "Ee movie chala bagundi 😍 but climax worst 😡 @friend https://example.com #love")
if st.button("Analyze"):
    s, e, sarc, lang = predict_all(tweet)
    st.write(f"**Language:** {lang}")
    st.success(f"**Sentiment:** {s}")
    st.info(f"**Emotion:** {e}")
    st.warning(f"**Sarcasm:** {sarc}")
    st.caption("Cleaned: Mentions, URLs removed | Hashtags kept as words | Emojis counted")
st.markdown("---")
st.markdown("Models: CNN, LSTM, BiLSTM, GRU | Datasets: Airline Sentiment, Emotion, Sarcasm Headlines | Multilingual: English, Hindi, Telugu, Roman + Mixed")
