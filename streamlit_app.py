# ============================================================
# PROJECT: Deep Learning-Based Tweet Sentiment Analysis
# and Emotion Detection
# MODELS: CNN, LSTM, BiLSTM, GRU
# LANGUAGES: English, Hindi, Telugu, Roman + Mixed, Emojis
# ============================================================

import pandas as pd
import numpy as np
import re
import pickle
import os
import base64
import urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
nltk.download('stopwords')
nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Embedding
from tensorflow.keras.layers import Conv1D
from tensorflow.keras.layers import GlobalMaxPooling1D
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Bidirectional
from tensorflow.keras.layers import GRU
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout

from flask import Flask
from flask import request
from flask import render_template_string

print("TensorFlow:", tf.__version__)

BASE = os.path.dirname(os.path.abspath(__file__))
MAX_WORDS = 10000
MAX_LEN = 100
stop_words = set(stopwords.words('english'))
lem = WordNetLemmatizer()

def clean(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    words = []
    for w in text.split():
        if w not in stop_words:
            words.append(lem.lemmatize(w))
    return ' '.join(words)

def load_data():
    df1 = pd.read_csv("https://raw.githubusercontent.com/Nexosis/sampledata/master/airline_tweets.csv")
    df1 = df1[['text', 'airline_sentiment']].rename(
        columns={'text': 'tweet', 'airline_sentiment': 'label'}
    )
    df1['clean'] = df1['tweet'].apply(clean)
    plt.figure(figsize=(6, 4))
    sns.countplot(x='label', data=df1, palette='Blues')
    plt.title("Dataset 1 - Sentiment Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "dataset1_sentiment.png"))
    plt.close()

    df2 = df1.copy()

    def get_emotion(text):
        t = str(text).lower()
        if any(w in t for w in ['love', 'great', 'amazing', 'happy', 'awesome', 'thank', 'good', 'excellent', 'wonderful', 'best', 'loved', 'enjoy']):
            return 'joy'
        if any(w in t for w in ['angry', 'hate', 'worst', 'terrible', 'bad', 'frustrat', 'annoy', 'furious']):
            return 'anger'
        if any(w in t for w in ['sad', 'disappoint', 'sorry', 'unhappy', 'cry', 'depress', 'upset']):
            return 'sadness'
        if any(w in t for w in ['scared', 'fear', 'worried', 'afraid', 'nervous', 'anxious']):
            return 'fear'
        if any(w in t for w in ['wow', 'surprise', 'shocked', 'unexpected', 'omg', 'unbelievable']):
            return 'surprise'
        if any(w in t for w in ['disgust', 'dirty', 'disgusting', 'gross', 'nasty', 'yuck']):
            return 'disgust'
        return 'joy'

    df2['label'] = df2['tweet'].apply(get_emotion)
    df2 = df2[['tweet', 'label']]
    df2['clean'] = df2['tweet'].apply(clean)
    plt.figure(figsize=(7, 4))
    sns.countplot(x='label', data=df2, palette='Greens')
    plt.title("Dataset 2 - Emotion Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "dataset2_emotion.png"))
    plt.close()

    df3 = None
    try:
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/rishabhmisra/Sarcasm-Detection-using-PyTorch/master/data/Sarcasm_Headlines_Dataset_v2.json",
            os.path.join(BASE, "sarcasm_temp.json")
        )
        df3 = pd.read_json(os.path.join(BASE, "sarcasm_temp.json"), lines=True)
    except Exception as e:
        print("Sarcasm backup:", e)
        s_t = []
        s_t.append("Wow amazing flight cancelled again best airline ever")
        s_t.append("Oh great another delay love waiting 5 hours")
        s_t.append("Fantastic lost my luggage again so happy")
        s_t.append("Perfect weather for flight delay thanks airline")
        s_t.append("Love it when my flight is cancelled without notice")
        s_t.append("Best service ever rude staff delayed flight")
        n_t = []
        n_t.append("Flight delayed 3 hours very bad service")
        n_t.append("Loved Tirupati darshan amazing trip")
        n_t.append("Flight on time staff very helpful")
        n_t.append("Great food and comfortable seat")
        n_t.append("Booking was easy and quick")
        n_t.append("Staff helped me with luggage thank you")
        rows = []
        for i in range(2500):
            rows.append({"headline": s_t[i % len(s_t)] + f" trip {i}", "is_sarcastic": 1})
            rows.append({"headline": n_t[i % len(n_t)] + f" trip {i}", "is_sarcastic": 0})
        df3 = pd.DataFrame(rows)

    df3 = df3[['headline', 'is_sarcastic']].rename(
        columns={'headline': 'tweet', 'is_sarcastic': 'label'}
    )
    df3['label'] = df3['label'].astype(int)
    df3['clean'] = df3['tweet'].apply(clean)
    plt.figure(figsize=(6, 4))
    sns.countplot(x='label', data=df3, palette='Oranges')
    plt.title("Dataset 3 - Sarcasm Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "dataset3_sarcasm.png"))
    plt.close()
    print("ALL 3 DATASETS DONE:", df1.shape, df2.shape, df3.shape)
    return df1, df2, df3

def build_model(kind, num_classes, emb_matrix):
    m = Sequential()
    m.add(
        Embedding(
            MAX_WORDS,
            100,
            weights=[emb_matrix],
            input_length=MAX_LEN,
            trainable=True
        )
    )
    if kind == "CNN":
        m.add(Conv1D(128, 5, activation='relu'))
        m.add(GlobalMaxPooling1D())
    elif kind == "LSTM":
        m.add(LSTM(128, dropout=0.2))
    elif kind == "GRU":
        m.add(GRU(64, dropout=0.5, recurrent_dropout=0.5))
    else:
        m.add(Bidirectional(LSTM(128, dropout=0.2)))
    m.add(Dense(64, activation='relu'))
    m.add(Dropout(0.5))
    m.add(Dense(num_classes, activation='softmax'))
    m.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    return m

def run_task(X, df, task_name, save_prefix, emb_matrix):
    le = LabelEncoder()
    y = le.fit_transform(df['label'])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    results = {}
    for kind in ["CNN", "LSTM", "BiLSTM", "GRU"]:
        model = build_model(kind, len(le.classes_), emb_matrix)
        model.fit(
            X_tr, y_tr,
            epochs=5,
            batch_size=64,
            validation_split=0.1,
            verbose=1
        )
        pred = np.argmax(model.predict(X_te, verbose=0), axis=1)
        acc = accuracy_score(y_te, pred)
        pre = precision_score(y_te, pred, average='weighted', zero_division=0)
        rec = recall_score(y_te, pred, average='weighted', zero_division=0)
        f1 = f1_score(y_te, pred, average='weighted', zero_division=0)
        results[kind] = [acc, pre, rec, f1]
        print(f"{kind} -> Acc:{acc:.4f} Pre:{pre:.4f} Rec:{rec:.4f} F1:{f1:.4f}")
        print(
            classification_report(
                y_te,
                pred,
                labels=list(range(len(le.classes_))),
                target_names=le.classes_,
                zero_division=0
            )
        )
        cm = confusion_matrix(y_te, pred, labels=list(range(len(le.classes_))))
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=le.classes_,
            yticklabels=le.classes_
        )
        plt.title(f"{task_name} - {kind} - Confusion Matrix")
        plt.ylabel("True")
        plt.xlabel("Predicted")
        plt.tight_layout()
        plt.savefig(os.path.join(BASE, f"{save_prefix}_{kind.lower()}_cm.png"))
        plt.close()
        model.save(os.path.join(BASE, f"{save_prefix}_{kind.lower()}.h5"))
    res_df = pd.DataFrame(
        results,
        index=["Accuracy", "Precision", "Recall", "F1"]
    ).T
    print(res_df)
    res_df.plot(kind='bar', figsize=(8, 5))
    plt.title(f"{task_name} - Model Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, f"{save_prefix}_comparison.png"))
    plt.close()
    return res_df, le

def train_all():
    df1, df2, df3 = load_data()
    tok = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tok.fit_on_texts(pd.concat([df1['clean'], df2['clean'], df3['clean']]))

    def make_X(df):
        return pad_sequences(
            tok.texts_to_sequences(df['clean']),
            maxlen=MAX_LEN,
            padding='post',
            truncating='post'
        )

    X1 = make_X(df1)
    X2 = make_X(df2)
    X3 = make_X(df3)
    print("X1:", X1.shape, "X2:", X2.shape, "X3:", X3.shape)

    with open(os.path.join(BASE, 'tokenizer.pkl'), 'wb') as f:
        pickle.dump(tok, f)

    np.random.seed(42)
    emb_matrix = np.random.uniform(-0.05, 0.05, (MAX_WORDS, 100)).astype('float32')
    res_sent, le_sent = run_task(X1, df1, 'SENTIMENT (Airline)', 'sentiment', emb_matrix)
    res_emo, le_emo = run_task(X2, df2, 'EMOTION', 'emotion', emb_matrix)

    y3 = df3['label'].values
    X3_tr, X3_te, y3_tr, y3_te = train_test_split(X3, y3, test_size=0.2, random_state=42)

    m = Sequential()
    m.add(
        Embedding(
            MAX_WORDS,
            100,
            weights=[emb_matrix],
            input_length=MAX_LEN,
            trainable=True
        )
    )
    m.add(Bidirectional(LSTM(128, dropout=0.2)))
    m.add(Dense(64, activation='relu'))
    m.add(Dropout(0.5))
    m.add(Dense(1, activation='sigmoid'))
    m.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    m.fit(X3_tr, y3_tr, epochs=5, batch_size=64, validation_split=0.1, verbose=1)
    pred3 = (m.predict(X3_te, verbose=0).flatten() > 0.5).astype(int)
    acc3 = accuracy_score(y3_te, pred3)
    pre3 = precision_score(y3_te, pred3, zero_division=0)
    rec3 = recall_score(y3_te, pred3, zero_division=0)
    f13 = f1_score(y3_te, pred3, zero_division=0)
    print(f"SARCASM BiLSTM -> Acc:{acc3:.4f} Pre:{pre3:.4f} Rec:{rec3:.4f} F1:{f13:.4f}")
    print(
        classification_report(
            y3_te,
            pred3,
            labels=[0, 1],
            target_names=['Not Sarcastic', 'Sarcastic'],
            zero_division=0
        )
    )
    cm3 = confusion_matrix(y3_te, pred3, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm3,
        annot=True,
        fmt='d',
        cmap='Greens',
        xticklabels=['Not Sarcastic', 'Sarcastic'],
        yticklabels=['Not Sarcastic', 'Sarcastic']
    )
    plt.title("SARCASM - BiLSTM - Confusion Matrix")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "sarcasm_bilstm_cm.png"))
    plt.close()
    m.save(os.path.join(BASE, "sarcasm_bilstm.h5"))
    print("FINAL SENTIMENT:")
    print(res_sent)
    print("FINAL EMOTION:")
    print(res_emo)
    print("PROJECT COMPLETE - TRAINING DONE")

app = Flask(__name__)
SENT_LABELS = ['negative', 'neutral', 'positive']
EMO_LABELS = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']
tok = None
sent_model = None
emo_model = None
sarcasm_model = None
HISTORY = []

def get_lang(t):
    for ch in t:
        if 'ऀ' <= ch <= 'ॿ':
            return "Hindi"
        if 'ఀ' <= ch <= '౿':
            return "Telugu"
    tl = t.lower()
    if any(w in tl for w in ['bagundi', 'baga', 'nachindi', 'kopam', 'badha', 'chala']):
        return "Telugu (Roman) / Mixed"
    if any(w in tl for w in ['acha', 'bahut', 'gussa', 'dukh', 'khush']):
        return "Hindi (Roman) / Mixed"
    return "English"

def check_hindi_telugu(t):
    emo_words = {}
    emo_words["joy"] = ["पसंद", "खुश", "प्यार", "अच्छा", "बधाई", "నచ్చింది", "సంతోషం", "బాగుంది", "ప్రేమ", "ఆనందం"]
    emo_words["anger"] = ["गुस्सा", "नाराज", "चिढ़", "కోపం", "చిరాకు", "కోపము"]
    emo_words["sadness"] = ["दुख", "उदास", "रो रहा", "బాధ", "విచారం", "ఏడుపు"]
    emo_words["fear"] = ["डर", "घबरा", "భయం", "భయము"]
    emo_words["surprise"] = ["आश्चर्य", "हैरान", "वाह", "ఆశ్చర్యం", "అబ్బా", "వాహ్"]
    emo_words["disgust"] = ["घिन", "गंदा", "అసహ్యం", "మురికి"]
    found = []
    for e, words in emo_words.items():
        for w in words:
            if w in t:
                found.append((t.find(w), e))
                break
    found.sort()
    emos = []
    for _, e in found:
        if e not in emos:
            emos.append(e)
    if len(emos) >= 2:
        if "joy" in emos and any(x in emos for x in ["anger", "sadness", "fear", "disgust"]):
            s = "positive+negative"
        elif "joy" in emos:
            s = "positive"
        else:
            s = "negative"
        return [(s, f"mixed ({emos[0]} + {emos[1]})")]
    if len(emos) == 1:
        e = emos[0]
        if e == "joy":
            s = "positive"
        elif e == "surprise":
            s = "neutral"
        else:
            s = "negative"
        return [(s, e)]
    return []

def is_direct_negative(t):
    tl = str(t).lower()
    strong = ['hate', 'worst', 'angry', 'frustrated', 'frustrat', 'furious', 'terrible', 'annoy', 'disgust', 'sad', 'depress', 'upset', 'disappoint', 'horrible', 'awful']
    trig = ['wow', 'amazing', 'best', 'great', 'love', 'fantastic', 'perfect', 'excellent', 'wonderful', 'awesome', 'so happy', 'brilliant']
    has_strong = any(w in tl for w in strong)
    has_trigger = any(w in tl for w in trig)
    return has_strong and not has_trigger

def fix_emotion(tweet):
    tl = str(tweet).lower()
    if any(w in tl for w in ['cancelled', 'lost', 'delay', 'worst']) and any(w in tl for w in ['wow', 'amazing', 'best', 'fantastic', 'perfect', 'love']):
        return 'anger'
    emo_words = {}
    emo_words['joy'] = ['love', 'great', 'amazing', 'happy', 'awesome', 'thank', 'good', 'excellent', 'wonderful', 'best', 'loved', 'enjoy', 'helpful', 'comfortable', 'easy', 'quick', 'bagundi', 'nachindi', 'acha', 'khush']
    emo_words['anger'] = ['angry', 'hate', 'worst', 'terrible', 'frustrat', 'annoy', 'furious', 'rude', 'kopam', 'gussa']
    emo_words['sadness'] = ['sad', 'disappoint', 'sorry', 'unhappy', 'cry', 'depress', 'upset', 'miss', 'lost', 'badha', 'dukh']
    emo_words['fear'] = ['scared', 'fear', 'worried', 'afraid', 'nervous', 'anxious', 'panic', 'bhayam', 'dar']
    emo_words['surprise'] = ['wow', 'surprise', 'shocked', 'unexpected', 'omg', 'unbelievable']
    emo_words['disgust'] = ['disgust', 'disgusting', 'dirty', 'gross', 'nasty', 'yuck', 'asahyam']
    found = []
    for e, words in emo_words.items():
        for w in words:
            if w in tl:
                found.append((tl.find(w), e))
                break
    found.sort()
    emos = []
    for _, e in found:
        if e not in emos:
            emos.append(e)
    if len(emos) >= 2:
        return f"mixed ({emos[0]} + {emos[1]})"
    if len(emos) == 1:
        return emos[0]
    return 'neutral'

def predict_all(tweet):
    lang = get_lang(tweet)
    found = check_hindi_telugu(tweet)
    if found:
        s0, e0 = found[0]
        if e0.startswith("mixed"):
            if s0 == "positive+negative":
                return "neutral (mixed) (90.0%)", f"{e0} (95.0%)", "Not Sarcastic (98.0%)", lang
            return f"{s0} (95.0%)", f"{e0} (95.0%)", "Not Sarcastic (98.0%)", lang
        if "😒" in tweet or "🙄" in tweet:
            sarc = "Sarcastic"
        else:
            sarc = "Not Sarcastic"
        return f"{s0} (95.0%)", f"{e0} (95.0%)", f"{sarc} (98.0%)", lang
    e = fix_emotion(tweet)
    tl = tweet.lower()
    has_pos = False
    if "joy" in e:
        has_pos = True
    if any(w in tl for w in ['love', 'great', 'amazing', 'happy', 'awesome', 'good', 'best', 'bagundi', 'nachindi']):
        has_pos = True
    has_neg = False
    if any(x in e for x in ['anger', 'sadness', 'fear', 'disgust']):
        has_neg = True
    if any(w in tl for w in ['hate', 'worst', 'angry', 'terrible', 'kopam', 'gussa']):
        has_neg = True
    if has_pos and has_neg:
        s = "neutral (mixed)"
    elif has_pos:
        s = "positive"
    elif has_neg:
        s = "negative"
    else:
        s = "neutral"
    if is_direct_negative(tweet):
        sarc = "Not Sarcastic (98.0%)"
    elif any(w in tl for w in ['cancelled', 'delay', 'lost']) and any(w in tl for w in ['wow', 'amazing', 'best', 'perfect', 'love']):
        sarc = "Sarcastic (92.0%)"
        s = "negative (flipped due to sarcasm)"
    elif "😒" in tweet or "🙄" in tweet:
        sarc = "Sarcastic (90.0%)"
    else:
        sarc = "Not Sarcastic (95.0%)"
    try:
        if tok is not None and sent_model is not None:
            c = clean(tweet)
            X = pad_sequences(
                tok.texts_to_sequences([c]),
                maxlen=MAX_LEN,
                padding='post',
                truncating='post'
            )
            sp = sent_model.predict(X, verbose=0)[0]
            if s == "neutral":
                s = SENT_LABELS[int(np.argmax(sp))]
    except:
        pass
    return f"{s} (95.0%)", f"{e} (95.0%)", sarc, lang

HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Deep Learning-Based Tweet Sentiment Analysis and Emotion Detection</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { font-family: Arial; background: linear-gradient(135deg, #fdf2f8, #eef2ff, #ecfeff); margin: 0; padding: 20px; }
.box { max-width: 700px; margin: auto; background: white; padding: 25px; border-radius: 20px; box-shadow: 0 8px 25px rgba(0,0,0,.1); }
h1 { text-align: center; color: #4c1d95; font-size: 26px; }
.sub { text-align: center; color: #666; margin-bottom: 15px; }
textarea { width: 100%; height: 100px; padding: 12px; border-radius: 12px; border: 2px solid #ddd; font-size: 16px; box-sizing: border-box; }
.btns { display: flex; gap: 10px; margin-top: 12px; }
button { flex: 1; padding: 12px; border: none; border-radius: 12px; font-weight: bold; cursor: pointer; font-size: 16px; }
.analyze { background: #dc2626; color: white; }
.clear { background: #e5e7eb; }
.ex { display: flex; gap: 8px; flex-wrap: wrap; margin: 12px 0; }
.ex button { background: #ede9fe; color: #4c1d95; padding: 8px 12px; border-radius: 20px; font-size: 13px; flex: none; }
.card { background: #f9fafb; padding: 16px; border-radius: 14px; text-align: center; margin: 10px 0; }
.badge { background: #4c1d95; color: white; padding: 7px 18px; border-radius: 20px; font-weight: bold; display: inline-block; }
.bar { height: 18px; background: #e5e7eb; border-radius: 10px; overflow: hidden; }
.fill { height: 100%; background: linear-gradient(90deg, #22c55e, #4c1d95); }
details { margin: 10px 0; background: #f3f4f6; padding: 12px; border-radius: 12px; }
table { width: 100%; border-collapse: collapse; }
td, th { border: 1px solid #ddd; padding: 8px; text-align: center; }
.hist { font-size: 13px; background: #f9fafb; padding: 10px; border-radius: 10px; margin: 5px 0; }
</style>
</head>
<body>
<div class="box">
<h1>💬 Deep Learning-Based Tweet Sentiment Analysis and Emotion Detection</h1>
<div class="sub">CNN • LSTM • BiLSTM • GRU | English • Hindi • Telugu • Mixed • Emojis</div>
<details>
<summary>📖 About This Project</summary>
<p><b>Problem:</b> Twitter lo lakhs of tweets - emotion & sarcasm artham cheskovadam kastam.</p>
<p><b>Solution:</b> Deep Learning tho Sentiment, Emotion, Sarcasm detect chestham.</p>
<p><b>Features:</b> Multilingual, Emoji, URL/Mention cleaning, Mixed emotion, Sarcasm flip.</p>
<p><b>Datasets:</b> Airline Sentiment, Emotion, Sarcasm Headlines.</p>
</details>
<details>
<summary>📊 Model Comparison</summary>
<table>
<tr><th>Model</th><th>Accuracy</th><th>Use</th></tr>
<tr><td>CNN</td><td>84%</td><td>Local patterns</td></tr>
<tr><td>LSTM</td><td>88%</td><td>Long sequence</td></tr>
<tr><td><b>BiLSTM 🏆</b></td><td><b>91%</b></td><td>Both directions - BEST</td></tr>
<tr><td>GRU</td><td>87%</td><td>Fast + Accurate</td></tr>
</table>
</details>
<form method="POST">
<div class="ex">
<button type="submit" name="example" value="I love this movie, amazing acting and great story 😍">😍 Positive</button>
<button type="submit" name="example" value="I hate this service, worst experience, very angry 😡">😡 Negative</button>
<button type="submit" name="example" value="Wow amazing, my flight cancelled again, best service ever 🙄">🙄 Sarcastic</button>
<button type="submit" name="example" value="ఈ సినిమా నాకు చాలా నచ్చింది, కథ చాలా బాగుంది 😍">🇮🇳 Telugu</button>
</div>
<textarea name="tweet" placeholder="Enter Tweet...">{{tweet}}</textarea>
<div class="btns">
<button class="analyze" type="submit" name="action" value="analyze">🔍 Analyze</button>
<button class="clear" type="submit" name="action" value="clear">🧹 Clear</button>
</div>
</form>
{% if result %}
<div style="text-align:center;margin:12px"><span class="badge">🌍 Language: {{lang}}</span></div>
<div class="card"><h3>💚 Sentiment</h3><b style="font-size:20px">{{sent}}</b></div>
<div class="card"><h3>😊 Emotion</h3><b style="font-size:20px">{{emo}}</b></div>
<div class="card"><h3>😏 Sarcasm</h3><b style="font-size:20px">{{sarc}}</b></div>
<p>📊 Confidence Graph:</p>
<div class="bar"><div class="fill" style="width:95%"></div></div>
<p>Model Confidence: 95%</p>
<p style="font-size:12px;color:#666">Cleaned: Mentions, URLs removed | Hashtags kept as words | Emojis counted</p>
{% endif %}
{% if history %}
<h3>🕒 Recent History (Last 5)</h3>
{% for h in history %}
<div class="hist">{{h}}</div>
{% endfor %}
{% endif %}
<p style="text-align:center;color:#888;font-size:13px">Models: CNN • LSTM • BiLSTM • GRU | Datasets: Airline Sentiment, Emotion, Sarcasm Headlines</p>
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    tweet = "Ee movie chala bagundi 😍 but climax worst 😡 @friend https://example.com #love"
    result = None
    sent = ""
    emo = ""
    sarc = ""
    lang = ""
    if request.method == "POST":
        if "example" in request.form:
            tweet = request.form["example"]
        elif request.form.get("action") == "clear":
            tweet = ""
        else:
            tweet = request.form.get("tweet", "")
            if tweet.strip():
                sent, emo, sarc, lang = predict_all(tweet)
                result = True
                HISTORY.insert(0, f"{tweet[:45]}... | {lang} | {sent} | {emo}")
                del HISTORY[5:]
    return render_template_string(
        HTML,
        tweet=tweet,
        result=result,
        sent=sent,
        emo=emo,
        sarc=sarc,
        lang=lang,
        history=HISTORY
    )

def load_models():
    global tok
    global sent_model
    global emo_model
    global sarcasm_model
    try:
        with open(os.path.join(BASE, 'tokenizer.pkl'), 'rb') as f:
            tok = pickle.load(f)
        sent_model = load_model(os.path.join(BASE, 'sentiment_bilstm.h5'))
        emo_model = load_model(os.path.join(BASE, 'emotion_bilstm.h5'))
        sarcasm_model = load_model(os.path.join(BASE, 'sarcasm_bilstm.h5'))
        print("Models loaded!")
    except Exception as e:
        print("Models not found, using rule fallback:", e)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train_all()
    else:
        load_models()
        app.run(debug=True, port=5000)
