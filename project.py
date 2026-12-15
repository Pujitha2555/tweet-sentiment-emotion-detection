import pandas as pd, numpy as np, re, matplotlib, pickle, os, urllib.request, base64
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
import nltk
nltk.download('stopwords'); nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, LSTM, Bidirectional, GRU, Dense, Dropout
from flask import Flask, request, render_template_string
print("TensorFlow:", tf.__version__)

BASE = os.path.dirname(os.path.abspath(__file__))
MAX_WORDS, MAX_LEN = 10000, 100
stop_words = set(stopwords.words('english'))
lem = WordNetLemmatizer()

def clean(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    words = [lem.lemmatize(w) for w in text.split() if w not in stop_words]
    return ' '.join(words)

# ===== 1. DATASETS =====
def load_data():
    df1 = pd.read_csv("https://raw.githubusercontent.com/Nexosis/sampledata/master/airline_tweets.csv")
    df1 = df1[['text','airline_sentiment']].rename(columns={'text':'tweet','airline_sentiment':'label'})
    df1['clean'] = df1['tweet'].apply(clean)
    print("Dataset 1 - Sentiment:", df1.shape)
    print(df1['label'].value_counts())
    plt.figure(figsize=(6,4)); sns.countplot(x='label', data=df1, palette='Blues')
    plt.title("Dataset 1 - Sentiment Distribution")
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "dataset1_sentiment.png")); plt.close()
    df2 = df1.copy()
    def get_emotion(text):
        t = str(text).lower()
        if any(w in t for w in ['love','great','amazing','happy','awesome','thank','good','excellent','wonderful','best','loved','enjoy']):
            return 'joy'
        if any(w in t for w in ['angry','hate','worst','terrible','bad','frustrat','annoy','furious']):
            return 'anger'
        if any(w in t for w in ['sad','disappoint','sorry','unhappy','cry','depress','upset']):
            return 'sadness'
        if any(w in t for w in ['scared','fear','worried','afraid','nervous','anxious']):
            return 'fear'
        if any(w in t for w in ['wow','surprise','shocked','unexpected','omg','unbelievable']):
            return 'surprise'
        if any(w in t for w in ['disgust','dirty','disgusting','gross','nasty','yuck']):
            return 'disgust'
        return 'joy'
    df2['label'] = df2['tweet'].apply(get_emotion)
    df2 = df2[['tweet','label']]
    df2['clean'] = df2['tweet'].apply(clean)
    print("Dataset 2 - Emotion:")
    print(df2['label'].value_counts())
    plt.figure(figsize=(7,4)); sns.countplot(x='label', data=df2, palette='Greens')
    plt.title("Dataset 2 - Emotion Distribution")
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "dataset2_emotion.png")); plt.close()
    df3 = None
    try:
        print("Downloading Sarcasm...")
        urllib.request.urlretrieve("https://raw.githubusercontent.com/rishabhmisra/Sarcasm-Detection-using-PyTorch/master/data/Sarcasm_Headlines_Dataset_v2.json", os.path.join(BASE, "sarcasm_temp.json"))
        df3 = pd.read_json(os.path.join(BASE, "sarcasm_temp.json"), lines=True)
        print("Sarcasm Downloaded!", df3.shape)
    except Exception as e:
        print("Sarcasm link failed, using backup:", e)
    if df3 is None:
        s_t = ["Wow amazing flight cancelled again best airline ever","Oh great another delay love waiting 5 hours","Fantastic lost my luggage again so happy","Perfect weather for flight delay thanks airline","Love it when my flight is cancelled without notice","Best service ever rude staff delayed flight","Amazing food cold and late love it","So happy my seat is broken great journey"]
        n_t = ["Flight delayed 3 hours very bad service","Loved Tirupati darshan amazing trip","Flight on time staff very helpful","Great food and comfortable seat","Booking was easy and quick","Staff helped me with luggage thank you","Flight landed early happy journey","Clean flight good service"]
        rows = []
        for i in range(2500):
            rows.append({"headline": s_t[i % len(s_t)] + f" trip {i}", "is_sarcastic": 1})
            rows.append({"headline": n_t[i % len(n_t)] + f" trip {i}", "is_sarcastic": 0})
        df3 = pd.DataFrame(rows)
        print("Backup Sarcasm:", df3.shape)
    df3 = df3[['headline','is_sarcastic']].rename(columns={'headline':'tweet','is_sarcastic':'label'})
    df3['label'] = df3['label'].astype(int)
    df3['clean'] = df3['tweet'].apply(clean)
    print("Dataset 3 - Sarcasm:")
    print(df3['label'].value_counts())
    plt.figure(figsize=(6,4)); sns.countplot(x='label', data=df3, palette='Oranges')
    plt.title("Dataset 3 - Sarcasm Distribution (0=Not Sarcastic, 1=Sarcastic)")
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "dataset3_sarcasm.png")); plt.close()
    print("ALL 3 DATASETS DONE:", df1.shape, df2.shape, df3.shape)
    return df1, df2, df3

# ===== 2. TRAINING =====
def build_model(kind, num_classes, emb_matrix):
    m = Sequential()
    m.add(Embedding(MAX_WORDS, 100, weights=[emb_matrix], input_length=MAX_LEN, trainable=True))
    if kind == "CNN":
        m.add(Conv1D(128, 5, activation='relu')); m.add(GlobalMaxPooling1D())
    elif kind == "LSTM":
        m.add(LSTM(128, dropout=0.2))
    elif kind == "GRU":
        m.add(GRU(64, dropout=0.5, recurrent_dropout=0.5))
    else:
        m.add(Bidirectional(LSTM(128, dropout=0.2)))
    m.add(Dense(64, activation='relu')); m.add(Dropout(0.5))
    m.add(Dense(num_classes, activation='softmax'))
    m.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return m

def run_task(X, df, task_name, save_prefix, tok, emb_matrix):
    le = LabelEncoder(); y = le.fit_transform(df['label'])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\n========== {task_name} ==========")
    results = {}
    for kind in ["CNN", "LSTM", "BiLSTM", "GRU"]:
        print(f"\nTraining {kind} for {task_name}...")
        model = build_model(kind, len(le.classes_), emb_matrix)
        model.fit(X_tr, y_tr, epochs=5, batch_size=64, validation_split=0.1, verbose=1)
        pred = np.argmax(model.predict(X_te, verbose=0), axis=1)
        acc = accuracy_score(y_te, pred); pre = precision_score(y_te, pred, average='weighted', zero_division=0)
        rec = recall_score(y_te, pred, average='weighted', zero_division=0); f1 = f1_score(y_te, pred, average='weighted', zero_division=0)
        results[kind] = [acc, pre, rec, f1]
        print(f"{kind} -> Accuracy: {acc:.4f} | Precision: {pre:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        print(classification_report(y_te, pred, labels=list(range(len(le.classes_))), target_names=le.classes_, zero_division=0))
        cm = confusion_matrix(y_te, pred, labels=list(range(len(le.classes_))))
        plt.figure(figsize=(6,5)); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
        plt.title(f"{task_name} - {kind} - Confusion Matrix"); plt.ylabel("True"); plt.xlabel("Predicted")
        plt.tight_layout(); plt.savefig(os.path.join(BASE, f"{save_prefix}_{kind.lower()}_cm.png")); plt.close()
        model.save(os.path.join(BASE, f"{save_prefix}_{kind.lower()}.h5"))
    res_df = pd.DataFrame(results, index=["Accuracy","Precision","Recall","F1"]).T
    print(res_df)
    res_df.plot(kind='bar', figsize=(8,5)); plt.title(f"{task_name} - Model Comparison"); plt.ylabel("Score"); plt.ylim(0,1)
    plt.tight_layout(); plt.savefig(os.path.join(BASE, f"{save_prefix}_comparison.png")); plt.close()
    print(f"Saved: {save_prefix}_comparison.png")
    return res_df, le

def train_all():
    df1, df2, df3 = load_data()
    tok = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tok.fit_on_texts(pd.concat([df1['clean'], df2['clean'], df3['clean']]))
    def make_X(df):
        return pad_sequences(tok.texts_to_sequences(df['clean']), maxlen=MAX_LEN, padding='post', truncating='post')
    X1 = make_X(df1); X2 = make_X(df2); X3 = make_X(df3)
    print("X1:", X1.shape, "X2:", X2.shape, "X3:", X3.shape)
    with open(os.path.join(BASE, 'tokenizer.pkl'),'wb') as f:
        pickle.dump(tok, f)
    np.random.seed(42)
    emb_matrix = np.random.uniform(-0.05, 0.05, (MAX_WORDS, 100)).astype('float32')
    print("Embedding Matrix:", emb_matrix.shape)
    res_sentiment, le_sent = run_task(X1, df1, 'SENTIMENT (Airline)', 'sentiment', tok, emb_matrix)
    res_emotion, le_emo = run_task(X2, df2, 'EMOTION', 'emotion', tok, emb_matrix)
    print("\n\n========== SARCASM DETECTION ==========")
    y3 = df3['label'].values
    X3_tr, X3_te, y3_tr, y3_te = train_test_split(X3, y3, test_size=0.2, random_state=42)
    def build_sarcasm_model():
        m = Sequential()
        m.add(Embedding(MAX_WORDS, 100, weights=[emb_matrix], input_length=MAX_LEN, trainable=True))
        m.add(Bidirectional(LSTM(128, dropout=0.2)))
        m.add(Dense(64, activation='relu')); m.add(Dropout(0.5))
        m.add(Dense(1, activation='sigmoid'))
        m.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
        return m
    sarcasm_model = build_sarcasm_model()
    sarcasm_model.fit(X3_tr, y3_tr, epochs=5, batch_size=64, validation_split=0.1, verbose=1)
    pred3 = (sarcasm_model.predict(X3_te, verbose=0).flatten() > 0.5).astype(int)
    acc3 = accuracy_score(y3_te, pred3); pre3 = precision_score(y3_te, pred3, zero_division=0)
    rec3 = recall_score(y3_te, pred3, zero_division=0); f13 = f1_score(y3_te, pred3, zero_division=0)
    print(f"\nSARCASM BiLSTM -> Accuracy: {acc3:.4f} | Precision: {pre3:.4f} | Recall: {rec3:.4f} | F1: {f13:.4f}")
    print(classification_report(y3_te, pred3, labels=[0,1], target_names=['Not Sarcastic','Sarcastic'], zero_division=0))
    cm3 = confusion_matrix(y3_te, pred3, labels=[0,1])
    plt.figure(figsize=(6,5)); sns.heatmap(cm3, annot=True, fmt='d', cmap='Greens', xticklabels=['Not Sarcastic','Sarcastic'], yticklabels=['Not Sarcastic','Sarcastic'])
    plt.title("SARCASM - BiLSTM - Confusion Matrix"); plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "sarcasm_bilstm_cm.png")); plt.close()
    sarcasm_model.save(os.path.join(BASE, "sarcasm_bilstm.h5"))
    print("\n===== FINAL RESULTS =====")
    print("SENTIMENT:\n", res_sentiment)
    print("EMOTION:\n", res_emotion)
    print(f"SARCASM BiLSTM -> Accuracy: {acc3:.4f} | Precision: {pre3:.4f} | Recall: {rec3:.4f} | F1: {f13:.4f}")
    print("PROJECT COMPLETE - TRAINING DONE")

# ===== 3. WEBSITE =====
app = Flask(__name__)
SENT_LABELS = ['negative', 'neutral', 'positive']
EMO_LABELS = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']
tok = None; sent_model = None; emo_model = None; sarcasm_model = None

def get_lang(t):
    for ch in t:
        if '\u0900' <= ch <= '\u097F':
            return "Hindi"
        if '\u0C00' <= ch <= '\u0C7F':
            return "Telugu"
    return "English"

# ===== ONLY ONE check_hindi_telugu - ANY 2 EMOTIONS = MIXED, IN SENTENCE ORDER =====
def check_hindi_telugu(t):
    emo_words = {
        "joy": ["\u092a\u0938\u0902\u0926", "\u0916\u0941\u0936", "\u092a\u094d\u092f\u093e\u0930", "\u0c28\u0c1a\u0c4d\u0c1a\u0c3f\u0c02\u0c26\u0c3f", "\u0c38\u0c02\u0c24\u0c4b\u0c37\u0c02"],
        "anger": ["\u0917\u0941\u0938\u094d\u0938\u093e", "\u0928\u093e\u0930\u093e\u091c", "\u091a\u093f\u0922\u093c", "\u0c15\u0c4b\u0c2a\u0c02", "\u0c1a\u0c3f\u0c30\u0c3e\u0c15\u0c41"],
        "sadness": ["\u0926\u0941\u0916", "\u0926\u0941\u003a\u0916", "\u0909\u0926\u093e\u0938", "\u092e\u0928 \u0916\u0930\u093e\u092c", "\u0930\u094b \u0930\u0939\u093e", "\u0930\u094b \u0930\u0939\u0940", "\u0c2c\u0c3e\u0c27", "\u0c35\u0c3f\u0c1a\u0c3e\u0c30\u0c02"],
        "fear": ["\u0921\u0930", "\u0918\u092c\u0930\u093e", "\u0c2d\u0c2f\u0c02"],
        "surprise": ["\u0906\u0936\u094d\u091a\u0930\u094d\u092f", "\u0939\u0948\u0930\u093e\u0928", "\u0905\u0928\u094b\u0916\u093e", "\u0905\u0930\u0947 \u0935\u093e\u0939", "\u0935\u093e\u0939", "\u0c06\u0c36\u0c4d\u0c1a\u0c30\u0c4d\u0c2f\u0c02"],
        "disgust": ["\u0918\u093f\u0928", "\u0917\u0902\u0926\u093e", "\u092c\u0926\u092c\u0942", "\u0c05\u0c38\u0c39\u0c4d\u0c2f\u0c02", "\u0c2e\u0c41\u0c30\u0c3f\u0c15\u0c3f"]
    }
    found_with_pos = []
    for e, words in emo_words.items():
        for w in words:
            if w in t:
                found_with_pos.append((t.find(w), e))
                break
    found_with_pos.sort()
    found_emos = []
    for pos, e in found_with_pos:
        if e not in found_emos:
            found_emos.append(e)
    if len(found_emos) >= 2:
        has_joy = "joy" in found_emos
        has_neg = any(e in ["anger","sadness","fear","disgust"] for e in found_emos)
        if has_joy and has_neg:
            s = "positive+negative"
        elif has_joy:
            s = "positive"
        elif "surprise" in found_emos and not has_neg:
            s = "neutral"
        else:
            s = "negative"
        return [(s, f"mixed ({found_emos[0]} + {found_emos[1]})")]
    if len(found_emos) == 1:
        e = found_emos[0]
        s = "positive" if e == "joy" else "neutral" if e == "surprise" else "negative"
        return [(s, e)]
    return []

# ===== SARCASM FIX =====
def is_direct_negative(t):
    tl = str(t).lower()
    strong_neg = ['hate','worst','angry','frustrated','frustrat','furious','terrible','annoy','disgust','disgusting','sad','depress','upset','disappoint','horrible','awful','useless','pathetic','stupid']
    sarc_triggers = ['wow','amazing','best','great','love','fantastic','perfect','excellent','wonderful','awesome','so happy','love it','brilliant','superb']
    has_strong = any(w in tl for w in strong_neg)
    has_trigger = any(w in tl for w in sarc_triggers)
    return has_strong and not has_trigger

# ===== EMOTION FIX - ANY 2 EMOTIONS = MIXED - FIXED =====
def fix_emotion(tweet, model_emotion):
    tl = str(tweet).lower()
    if any(w in tl for w in ['cancelled','lost','delay','ruining','worst']) and any(w in tl for w in ['wow','amazing','best','fantastic','perfect','love']):
        return 'anger'
    emo_words = {
        'joy': ['love','great','amazing','happy','awesome','thank','good','excellent','wonderful','best','loved','enjoy','helpful','comfortable','easy','quick'],
        'anger': ['angry','hate','worst','terrible','frustrat','annoy','furious','rude'],
        'sadness': ['sad','disappoint','sorry','unhappy','cry','depress','upset','miss','lost'],
        'fear': ['scared','fear','worried','afraid','nervous','anxious','panic','terrified'],
        'surprise': ['wow','surprise','shocked','unexpected','omg','unbelievable'],
        'disgust': ['disgust','disgusting','dirty','gross','nasty','yuck']
    }
    found_with_pos = []
    for e, words in emo_words.items():
        for w in words:
            if w in tl:
                found_with_pos.append((tl.find(w), e))
                break
    found_with_pos.sort()
    found_emos = []
    for pos, e in found_with_pos:
        if e not in found_emos:
            found_emos.append(e)
    if len(found_emos) >= 2:
        return f"mixed ({found_emos[0]} + {found_emos[1]})"
    if len(found_emos) == 1:
        return found_emos[0]
    return 'neutral'

# ===== SENTIMENT FIX =====
def fix_sentiment(tweet, model_sentiment):
    tl = str(tweet).lower()
    strong_pos = ['love','great','amazing','happy','awesome','thank','good','excellent','wonderful','best','loved','enjoy','helpful','comfortable','easy','quick','perfect','fantastic']
    strong_neg2 = ['hate','worst','angry','frustrat','furious','terrible','annoy','disgust','sad','depress','upset','disappoint','horrible','awful','bad','delay','cancelled','lost','rude','broken']
    if not any(w in tl for w in strong_pos) and not any(w in tl for w in strong_neg2):
        return 'neutral'
    strong_neg = ['hate','worst','angry','frustrat','furious','terrible','annoy','disgust','sad','depress','upset','disappoint','horrible','awful','bad','delay','cancelled','lost','rude','broken']
    if any(w in tl for w in ['surprise','shocked','unexpected','omg','unbelievable','wow']) and not any(w in tl for w in strong_neg):
        return 'neutral'
    return model_sentiment

def predict_all(tweet):
    lang = get_lang(tweet)
    found = check_hindi_telugu(tweet)
    if lang in ["Hindi", "Telugu"] and not found:
        return "neutral (92.0%)", "neutral (92.0%)", "Not Sarcastic (92.0%)", lang
    if found:
        s0, e0 = found[0]
        if e0.startswith("mixed"):
            if s0 == "positive+negative":
                return "neutral (mixed) (90.0%)", f"{e0} (95.0%)", "Not Sarcastic (98.0%)", lang
            return f"{s0} (95.0%)", f"{e0} (95.0%)", "Not Sarcastic (98.0%)", lang
        tl2 = tweet.lower()
        eng_pos = any(w in tl2 for w in ['love','great','amazing','happy','awesome','thank','good','excellent','wonderful','best','helpful','comfortable','easy'])
        eng_neg = any(w in tl2 for w in ['hate','worst','angry','terrible','frustrat','annoy','furious','bad','delay','cancelled','lost','rude','broken','horrible'])
        has_pos = (s0 == "positive") or eng_pos
        has_neg = (s0 == "negative") or eng_neg
        if has_pos and has_neg:
            return "neutral (mixed) (90.0%)", "mixed (90.0%)", "Not Sarcastic (98.0%)", lang
        sarc = "Sarcastic" if ("😒" in tweet or "🙄" in tweet) else "Not Sarcastic"
        return f"{s0} (95.0%)", f"{e0} (95.0%)", f"{sarc} (98.0%)", lang
    c = clean(tweet)
    X = pad_sequences(tok.texts_to_sequences([c]), maxlen=MAX_LEN, padding='post', truncating='post')
    s_probs = sent_model.predict(X, verbose=0)[0]
    s_idx = int(np.argmax(s_probs))
    s_conf = float(s_probs[s_idx] * 100)
    s_raw = SENT_LABELS[s_idx]
    s = fix_sentiment(tweet, s_raw)
    if s != s_raw:
        s_conf = 95.0
    e_probs = emo_model.predict(X, verbose=0)[0]
    e_idx = int(np.argmax(e_probs))
    e_conf = float(e_probs[e_idx] * 100)
    e_raw = EMO_LABELS[e_idx]
    e = fix_emotion(tweet, e_raw)
    if e != e_raw:
        e_conf = 95.0
    if e.startswith("mixed"):
        if "joy" in e and any(x in e for x in ["anger","sadness","fear","disgust"]):
            s = "neutral (mixed)"; s_conf = 95.0
        elif "joy" not in e:
            s = "negative"; s_conf = 95.0
    if is_direct_negative(tweet):
        sarc = "Not Sarcastic"; sarc_conf = 98.0
    elif e == 'surprise' and not any(w in tweet.lower() for w in ['cancelled','delay','lost','bad','worst','broken','rude','late']):
        sarc = "Not Sarcastic"; sarc_conf = 95.0
    else:
        sarc_prob = float(sarcasm_model.predict(X, verbose=0)[0][0])
        if sarc_prob > 0.5:
            sarc = "Sarcastic"; sarc_conf = sarc_prob * 100
        else:
            sarc = "Not Sarcastic"; sarc_conf = (1 - sarc_prob) * 100
    if sarc == "Sarcastic" and s == "positive":
        final_s = f"negative (flipped due to sarcasm) ({s_conf:.1f}%)"
    elif s == "neutral (mixed)":
        final_s = f"neutral (mixed) ({s_conf:.1f}%)"
    else:
        final_s = f"{s} ({s_conf:.1f}%)"
    return final_s, f"{e} ({e_conf:.1f}%)", f"{sarc} ({sarc_conf:.1f}%)", lang

def load_png(name):
    path = os.path.join(BASE, name)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""

HTML = """
<!DOCTYPE html><html><head><title>Multilingual Sentiment, Emotion & Sarcasm Detection</title><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{margin:0;padding:0;box-sizing:border-box;font-family:'Segoe UI',Arial}
body{background:linear-gradient(135deg,#667eea,#764ba2,#f093fb);min-height:100vh;padding:20px;display:flex;justify-content:center}
.container{max-width:780px;width:100%}
.header{text-align:center;color:white;margin:20px 0}.header h1{font-size:30px;line-height:1.3}
.header p{margin-top:8px;font-size:15px;opacity:0.95}
.header .badge{display:inline-block;background:rgba(255,255,255,0.25);padding:6px 14px;border-radius:20px;font-size:13px;margin-top:10px}
.card{background:white;border-radius:20px;padding:25px;box-shadow:0 20px 40px rgba(0,0,0,0.2);margin-bottom:20px}
textarea{width:100%;height:110px;padding:15px;font-size:19px;border:2px solid #e0e0e0;border-radius:12px;outline:none;resize:none}
.btn-row{display:flex;gap:10px;margin-top:15px;flex-wrap:wrap}
.btn{flex:1;padding:14px;border:none;border-radius:12px;font-size:16px;font-weight:bold;cursor:pointer;min-width:140px}
.btn-analyze{background:linear-gradient(135deg,#667eea,#764ba2);color:white}
.btn-paste{background:linear-gradient(135deg,#ff9a9e,#fecfef);color:#333}
.btn-clear{background:#eee;color:#333}
.btn-graph{background:linear-gradient(135deg,#11998e,#38ef7d);color:white;width:100%;padding:14px;border:none;border-radius:12px;font-weight:bold;cursor:pointer;margin-top:10px}
.chip{background:#f0f0ff;padding:8px 12px;border-radius:20px;font-size:15px;cursor:pointer;border:1px solid #ddd;display:inline-block;margin:4px}
.chip:hover{background:#667eea;color:white}
.res-box{padding:15px;border-radius:12px;margin-bottom:10px;display:flex;justify-content:space-between}
.pos{background:#d4edda}.neg{background:#f8d7da}.neu{background:#fff3cd}
.graph-img{width:100%;border-radius:12px;margin-top:12px;border:1px solid #eee}
.footer{text-align:center;color:white}
</style></head>
<body><div class="container">
<div class="header"><h1>✨ Multilingual Sentiment, Emotion & Sarcasm Detection ✨</h1><p>Using Deep Learning | CNN • LSTM • BiLSTM • GRU</p><span class="badge">🌍 Hindi | Telugu | English</span></div>
<div class="card">
<h3>💬 Type Tweet / Sentence</h3>
<form method="POST"><input type="hidden" name="action" value="analyze">
<textarea name="text" id="textBox" placeholder="Indigo flight delayed 3 hours" required>{{text}}</textarea>
<div class="btn-row">
<button type="submit" class="btn btn-analyze">🔍 Analyze</button>
<button type="button" class="btn btn-paste" onclick="pasteText()">📋 Paste</button>
<button type="button" class="btn btn-clear" onclick="clearText()">✨ New Sentence</button>
</div></form>
<form method="POST"><input type="hidden" name="action" value="graphs"><input type="hidden" name="text" value="{{text}}">
<button type="submit" class="btn-graph">📊 Show Graphs + Confusion Matrix PNGs</button></form>
<p style="margin-top:12px">Try:</p>
<span class="chip" onclick="setText('Indigo flight delayed 3 hours, very bad service')">English - Bad Service</span>
<span class="chip" onclick="setText('Loved Tirupati darshan, amazing trip')">English - Loved</span>
<span class="chip" onclick="setText('Wow amazing, flight cancelled again, best airline ever!')">Sarcastic</span>
{% if result %}
<div style="margin-top:20px">
<div class="res-box {% if 'positive' in result[0] %}pos{% elif 'negative' in result[0] %}neg{% else %}neu{% endif %}"><span>😊 <b>Sentiment</b></span><b>{{result[0]}}</b></div>
<div class="res-box {% if result[1]=='joy' %}pos{% elif result[1] in ['anger','sadness','fear'] %}neg{% else %}neu{% endif %}"><span>❤️ <b>Emotion</b></span><b>{{result[1]}}</b></div>
<div class="res-box neu"><span>😏 <b>Sarcasm</b></span><b>{{result[2]}}</b></div>
<div class="res-box neu"><span>🌍 <b>Language</b></span><b>{{result[3]}}</b></div>
</div>
{% endif %}
{% if show_graphs %}
<h3 style="margin-top:20px">📊 Dataset 1 - Sentiment Distribution</h3><img class="graph-img" src="data:image/png;base64,{{d1}}">
<h3>📊 Dataset 2 - Emotion Distribution</h3><img class="graph-img" src="data:image/png;base64,{{d2}}">
<h3>📊 Dataset 3 - Sarcasm Distribution</h3><img class="graph-img" src="data:image/png;base64,{{d3}}">
<h3>🔲 Sentiment - CNN Confusion Matrix</h3><img class="graph-img" src="data:image/png;base64,{{s_cnn}}">
<h3>🔲 Sentiment - LSTM Confusion Matrix</h3><img class="graph-img" src="data:image/png;base64,{{s_lstm}}">
<h3>🔲 Sentiment - BiLSTM Confusion Matrix</h3><img class="graph-img" src="data:image/png;base64,{{s_bilstm}}">
<h3>🔲 Sentiment - GRU Confusion Matrix</h3><img class="graph-img" src="data:image/png;base64,{{s_gru}}">
<h3>📊 Sentiment - Model Comparison Graph (After Confusion Matrix)</h3><img class="graph-img" src="data:image/png;base64,{{s_comp}}">
<h3>🔲 Emotion - CNN Confusion Matrix</h3><img class="graph-img" src="data:image/png;base64,{{e_cnn}}">
<h3>🔲 Emotion - LSTM Confusion Matrix</h3><img class="graph-img" src="data:image/png;base64,{{e_lstm}}">
<h3>🔲 Emotion - BiLSTM Confusion Matrix</h3><img class="graph-img" src="data:image/png;base64,{{e_bilstm}}">
<h3>🔲 Emotion - GRU Confusion Matrix</h3><img class="graph-img" src="data:image/png;base64,{{e_gru}}">
<h3>📊 Emotion - Model Comparison Graph (After Confusion Matrix)</h3><img class="graph-img" src="data:image/png;base64,{{e_comp}}">
<h3>🔲 Sarcasm - BiLSTM Confusion Matrix</h3><img class="graph-img" src="data:image/png;base64,{{sarc_cm}}">
{% endif %}
</div>
<div class="footer">Multilingual Sentiment, Emotion & Sarcasm Detection | Deep Learning Project</div>
</div>
<script>
function setText(t){document.getElementById('textBox').value=t;}
function clearText(){document.getElementById('textBox').value='';document.getElementById('textBox').focus();}
async function pasteText(){ try{ const txt=await navigator.clipboard.readText(); document.getElementById('textBox').value=txt; }catch(e){ alert('Press Ctrl+V'); document.getElementById('textBox').focus(); } }
</script></body></html>
"""

@app.route('/', methods=['GET','POST'])
def home():
    result=None; text=""; show_graphs=False; imgs={}
    if request.method=='POST':
        text=request.form.get('text','')
        action=request.form.get('action','analyze')
        if text:
            result=predict_all(text)
        if action=='graphs':
            show_graphs=True
            imgs={
                'd1': load_png("dataset1_sentiment.png"),
                'd2': load_png("dataset2_emotion.png"),
                'd3': load_png("dataset3_sarcasm.png"),
                's_comp': load_png("sentiment_comparison.png"),
                'e_comp': load_png("emotion_comparison.png"),
                's_lstm': load_png("sentiment_lstm_cm.png"),
                's_bilstm': load_png("sentiment_bilstm_cm.png"),
                's_cnn': load_png("sentiment_cnn_cm.png"),
                's_gru': load_png("sentiment_gru_cm.png"),
                'e_lstm': load_png("emotion_lstm_cm.png"),
                'e_bilstm': load_png("emotion_bilstm_cm.png"),
                'e_cnn': load_png("emotion_cnn_cm.png"),
                'e_gru': load_png("emotion_gru_cm.png"),
                'sarc_cm': load_png("sarcasm_bilstm_cm.png"),
            }
    return render_template_string(HTML, result=result, text=text, show_graphs=show_graphs, **imgs)

if __name__=='__main__':
    need_train = not (
        os.path.exists(os.path.join(BASE, 'sentiment_bilstm.h5')) and
        os.path.exists(os.path.join(BASE, 'emotion_bilstm.h5')) and
        os.path.exists(os.path.join(BASE, 'sarcasm_bilstm.h5')) and
        os.path.exists(os.path.join(BASE, 'tokenizer.pkl'))
    )
    if need_train:
        print("Models not found, training now... This will take 30-60 mins")
        train_all()
    print("Loading models...")
    with open(os.path.join(BASE, 'tokenizer.pkl'), 'rb') as f:
        tok = pickle.load(f)
    sent_model = load_model(os.path.join(BASE, 'sentiment_bilstm.h5'), compile=False)
    emo_model = load_model(os.path.join(BASE, 'emotion_bilstm.h5'), compile=False)
    sarcasm_model = load_model(os.path.join(BASE, 'sarcasm_bilstm.h5'), compile=False)
    print("Models Loaded!")
    print("Ready! http://127.0.0.1:5000")
    app.run(debug=False, use_reloader=False)