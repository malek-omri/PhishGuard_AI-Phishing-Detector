"""
AI Phishing / Spam Email Detector
===================================
Dataset  : SpamAssassin (completeSpamAssassin.csv)
Columns  : Body (text)  |  Label  (0 = legit, 1 = spam/phishing)
Approach : TF-IDF  +  Logistic Regression (or LinearSVC)
Run      : python app.py
Web UI   : http://127.0.0.1:5000
"""

import os, re, string, pickle, pathlib
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template_string

from sklearn.pipeline                 import Pipeline
from sklearn.feature_extraction.text  import TfidfVectorizer
from sklearn.linear_model             import LogisticRegression
from sklearn.svm                      import LinearSVC
from sklearn.calibration              import CalibratedClassifierCV
from sklearn.model_selection          import train_test_split
from sklearn.metrics                  import (classification_report,
                                              confusion_matrix, accuracy_score)

# ──────────────────────────────────────────────
# 0.  CONFIGURATION
# ──────────────────────────────────────────────
DATASET_PATH  = "completeSpamAssassin.csv"
MODEL_PATH    = "phishing_model.pkl"

# Exact column names in the CSV
TEXT_COL      = "Body"     # email content column
LABEL_COL     = "Label"    # 0 = legit, 1 = spam/phishing

CLASSIFIER    = "lr"       # "lr" = Logistic Regression  |  "svm" = LinearSVC
TEST_SIZE     = 0.2
RANDOM_STATE  = 42
# ──────────────────────────────────────────────


# ══════════════════════════════════════════════
# 1.  TEXT PRE-PROCESSING
# ══════════════════════════════════════════════

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)                  # strip HTML tags
    text = re.sub(r"http\S+|www\.\S+", " URL ", text)     # replace URLs
    text = re.sub(r"\S+@\S+", " EMAIL ", text)             # replace email addresses
    text = re.sub(r"\d+", " NUM ", text)                   # replace numbers
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ══════════════════════════════════════════════
# 2.  DATASET LOADING
# ══════════════════════════════════════════════

def load_dataset(path: str) -> pd.DataFrame:
    print(f"[dataset] Loading '{path}' …")
    df = pd.read_csv(path)
    print(f"[dataset] Shape: {df.shape}  |  Columns: {list(df.columns)}")

    df = df[[TEXT_COL, LABEL_COL]].dropna()
    df.columns = ["text", "label"]
    df["label"] = df["label"].astype(int)

    counts = df["label"].value_counts()
    print(f"[dataset] Legit (0): {counts.get(0,0)}  |  Spam/Phishing (1): {counts.get(1,0)}")
    return df


# ══════════════════════════════════════════════
# 3.  MODEL TRAINING
# ══════════════════════════════════════════════

def build_pipeline(classifier: str) -> Pipeline:
    tfidf = TfidfVectorizer(
        preprocessor  = clean_text,
        ngram_range   = (1, 2),
        max_features  = 50_000,
        sublinear_tf  = True,
        min_df        = 2,
    )
    if classifier == "svm":
        clf = CalibratedClassifierCV(LinearSVC(max_iter=2000, C=1.0))
    else:
        clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                                 class_weight="balanced")
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def train(dataset_path: str, model_path: str):
    df = load_dataset(dataset_path)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"]
    )
    print(f"\n[train] Training {CLASSIFIER.upper()} on {len(X_train)} samples …")

    pipe = build_pipeline(CLASSIFIER)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    cm     = confusion_matrix(y_test, y_pred)

    print(f"\n[eval]  Accuracy : {acc:.4f}")
    print(f"[eval]  Report   :\n{classification_report(y_test, y_pred, target_names=['Legit','Spam/Phishing'])}")
    print(f"[eval]  Confusion matrix:\n{cm}")

    with open(model_path, "wb") as f:
        pickle.dump({"pipeline": pipe, "accuracy": acc, "cm": cm.tolist()}, f)
    print(f"\n[model] Saved to '{model_path}'")
    return pipe, acc


# ══════════════════════════════════════════════
# 4.  WEB INTERFACE  (Flask + inline HTML)
# ══════════════════════════════════════════════

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Phishing Email Detector</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: 'Courier New', Courier, monospace;
    background: #f0ede8;
    color: #1a1a1a;
    min-height: 100vh;
    padding: 2rem 1rem;
  }

  .wrap { max-width: 760px; margin: 0 auto; }

  /* ── header ── */
  header {
    border: 2px solid #1a1a1a;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1.6rem;
    background: #fff;
    position: relative;
  }
  header::after {
    content: '';
    position: absolute;
    bottom: -5px; right: -5px;
    width: 100%; height: 100%;
    border: 2px solid #1a1a1a;
    z-index: -1;
  }
  header h1 { font-size: 1.5rem; letter-spacing: 0.04em; text-transform: uppercase; }
  header p  { font-size: 0.78rem; color: #555; margin-top: 0.35rem; }
  .badge {
    display: inline-block;
    background: #1a1a1a; color: #f0ede8;
    font-size: 0.65rem; padding: 2px 7px;
    margin-right: 5px; letter-spacing: 0.08em; text-transform: uppercase;
  }

  /* ── card ── */
  .card {
    background: #fff;
    border: 2px solid #1a1a1a;
    padding: 1.4rem;
    margin-bottom: 1.4rem;
    position: relative;
  }
  .card::after {
    content: '';
    position: absolute;
    bottom: -5px; right: -5px;
    width: 100%; height: 100%;
    border: 2px solid #1a1a1a;
    z-index: -1;
  }
  .card label {
    display: block;
    font-size: 0.72rem; font-weight: bold;
    text-transform: uppercase; letter-spacing: 0.08em;
    margin-bottom: 0.6rem;
  }

  /* ── model info grid ── */
  .info-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.8rem; }
  .info-grid .item .k { color: #777; font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.06em; }
  .info-grid .item .v { font-size: 0.95rem; font-weight: bold; margin-top: 1px; }

  /* ── stats row ── */
  .stats-row {
    display: grid; grid-template-columns: repeat(3, 1fr);
    gap: 0.5rem; margin-top: 0.8rem;
  }
  .stat-box {
    border: 1.5px solid #ddd; padding: 0.5rem 0.7rem; background: #faf9f7;
    text-align: center;
  }
  .stat-box .sk { font-size: 0.62rem; color: #888; text-transform: uppercase; letter-spacing: 0.06em; }
  .stat-box .sv { font-size: 1rem; font-weight: bold; }

  /* ── textarea ── */
  textarea {
    width: 100%; height: 190px;
    border: 1.5px solid #bbb; padding: 0.8rem;
    font-family: inherit; font-size: 0.85rem;
    background: #faf9f7; resize: vertical; outline: none;
    transition: border-color 0.2s;
  }
  textarea:focus { border-color: #1a1a1a; }

  /* ── sample buttons ── */
  .sample-row { margin-top: 0.6rem; display: flex; gap: 0.4rem; flex-wrap: wrap; }
  .sample-btn {
    font-family: inherit; font-size: 0.7rem;
    padding: 4px 10px; cursor: pointer;
    border: 1.5px solid #aaa; background: #f0ede8;
    color: #444; text-transform: uppercase; letter-spacing: 0.05em;
    transition: all 0.15s;
  }
  .sample-btn:hover { border-color: #1a1a1a; color: #1a1a1a; }

  /* ── action buttons ── */
  .btn-row { margin-top: 1rem; display: flex; gap: 0.5rem; align-items: center; }
  button.primary {
    padding: 0.65rem 1.6rem;
    background: #1a1a1a; color: #f0ede8;
    border: none; font-family: inherit; font-size: 0.85rem;
    text-transform: uppercase; letter-spacing: 0.08em;
    cursor: pointer; transition: background 0.15s;
  }
  button.primary:hover    { background: #333; }
  button.primary:disabled { background: #999; cursor: not-allowed; }
  button.secondary {
    padding: 0.65rem 1.2rem;
    background: transparent; color: #555;
    border: 1.5px solid #aaa; font-family: inherit; font-size: 0.85rem;
    text-transform: uppercase; letter-spacing: 0.08em;
    cursor: pointer; transition: all 0.15s;
  }
  button.secondary:hover { background: #eee; color: #1a1a1a; border-color: #1a1a1a; }

  .loader { display: none; font-size: 0.8rem; color: #777; letter-spacing: 0.05em; }
  .loader.active { display: inline-block; }

  /* ── result ── */
  #result { display: none; }
  .verdict {
    font-size: 1.4rem; font-weight: bold;
    text-transform: uppercase; letter-spacing: 0.1em;
    padding-bottom: 0.6rem; border-bottom: 2px solid #1a1a1a;
    margin-bottom: 0.8rem;
  }
  .verdict.phishing { color: #c0392b; }
  .verdict.legit    { color: #27ae60; }

  .prob-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.8rem; margin-top: 0.6rem; }
  .prob-item { }
  .prob-item .pk { font-size: 0.65rem; color: #777; text-transform: uppercase; letter-spacing: 0.06em; }
  .prob-item .pv { font-size: 1.1rem; font-weight: bold; margin: 2px 0 4px; }
  .bar-wrap {
    height: 10px; background: #e8e5e0;
    border: 1px solid #ccc; overflow: hidden;
  }
  .bar-fill { height: 100%; transition: width 0.5s ease; }
  .bar-fill.phishing { background: #c0392b; }
  .bar-fill.legit    { background: #27ae60; }

  /* ── keywords ── */
  #kw-section { display: none; }
  .kw-list { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.6rem; }
  .kw-chip {
    background: #fdf0ee; border: 1px solid #e8b4ae;
    color: #8b2020; padding: 3px 9px; font-size: 0.72rem;
  }

  footer {
    font-size: 0.7rem; color: #aaa;
    text-align: center; margin-top: 2rem; letter-spacing: 0.04em;
  }
</style>
</head>
<body>
<div class="wrap">

  <!-- ── Header ── -->
  <header>
    <h1>🛡 Phishing Email Detector</h1>
    <p>
      <span class="badge">SpamAssassin</span>
      <span class="badge">{{ model_info.classifier }}</span>
      <span class="badge">TF-IDF</span>
      Paste an email and the model tells you whether it's spam / phishing.
    </p>
  </header>

  <!-- ── Model info ── -->
  <div class="card">
    <label>Model Info</label>
    <div class="info-grid">
      <div class="item">
        <div class="k">Classifier</div>
        <div class="v">{{ model_info.classifier }}</div>
      </div>
      <div class="item">
        <div class="k">Features</div>
        <div class="v">TF-IDF 1–2 grams</div>
      </div>
      <div class="item">
        <div class="k">Test accuracy</div>
        <div class="v">{{ model_info.accuracy }}</div>
      </div>
      <div class="item">
        <div class="k">Vocabulary size</div>
        <div class="v">{{ model_info.vocab_size }}</div>
      </div>
    </div>
    <div class="stats-row">
      <div class="stat-box">
        <div class="sk">Dataset</div>
        <div class="sv">SpamAssassin</div>
      </div>
      <div class="stat-box">
        <div class="sk">Total emails</div>
        <div class="sv">6,046</div>
      </div>
      <div class="stat-box">
        <div class="sk">Spam ratio</div>
        <div class="sv">31.4 %</div>
      </div>
    </div>
  </div>

  <!-- ── Input ── -->
  <div class="card">
    <label>Email Content</label>
    <textarea id="emailInput" placeholder="Paste the full email text here (subject + body) …"></textarea>

    <!-- quick-load samples -->
    <div class="sample-row">
      <span style="font-size:0.68rem; color:#888; align-self:center;">Try a sample →</span>
      <button class="sample-btn" onclick="loadSample('spam')">Spam sample</button>
      <button class="sample-btn" onclick="loadSample('legit')">Legit sample</button>
    </div>

    <div class="btn-row">
      <button class="primary" id="analyzeBtn" onclick="analyze()">Analyze Email</button>
      <button class="secondary" onclick="clearAll()">Clear</button>
      <span class="loader" id="loader">Analyzing …</span>
    </div>
  </div>

  <!-- ── Result ── -->
  <div class="card" id="result">
    <label>Classification Result</label>
    <div class="verdict" id="verdictText"></div>

    <div class="prob-grid">
      <div class="prob-item">
        <div class="pk">Spam / Phishing probability</div>
        <div class="pv" id="probPhish">–</div>
        <div class="bar-wrap"><div class="bar-fill phishing" id="barPhish" style="width:0%"></div></div>
      </div>
      <div class="prob-item">
        <div class="pk">Legitimate probability</div>
        <div class="pv" id="probLegit">–</div>
        <div class="bar-wrap"><div class="bar-fill legit" id="barLegit" style="width:0%"></div></div>
      </div>
    </div>
  </div>

  <!-- ── Keywords ── -->
  <div class="card" id="kw-section">
    <label>Top Suspicious Keywords Detected</label>
    <div class="kw-list" id="kwList"></div>
  </div>

  <footer>Student project · Flask + scikit-learn · SpamAssassin dataset &nbsp;|&nbsp; Press Ctrl+Enter to analyse</footer>
</div>

<script>
const SPAM_SAMPLE = `Subject: Congratulations! You've been selected

Dear Winner,

You have been selected to receive a $1,000,000 prize!
Click the link below to claim your reward immediately.
This offer expires in 24 hours. Act now!

http://claim-your-prize-now.xyz/winner?id=84729

Your bank details are required to process the transfer.
Send your account number and password to claim@freeprize.net

Best regards,
The Prize Committee`;

const LEGIT_SAMPLE = `Subject: Team meeting notes – Thursday

Hi everyone,

Just a quick follow-up from today's meeting. We agreed on the following action items:

1. Alice will finish the report by Friday
2. Bob will schedule the client call for next week
3. Everyone should review the Q3 slides before Monday

Please let me know if I missed anything.

Thanks,
Sarah`;

function loadSample(type) {
  document.getElementById('emailInput').value = type === 'spam' ? SPAM_SAMPLE : LEGIT_SAMPLE;
}

async function analyze() {
  const text = document.getElementById('emailInput').value.trim();
  if (!text) { alert('Please paste an email first.'); return; }

  document.getElementById('analyzeBtn').disabled = true;
  document.getElementById('loader').classList.add('active');
  document.getElementById('result').style.display = 'none';
  document.getElementById('kw-section').style.display = 'none';

  try {
    const res  = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    const data = await res.json();
    if (data.error) { alert('Error: ' + data.error); return; }

    const isSpam = data.label === 1;
    const cls    = isSpam ? 'phishing' : 'legit';
    const label  = isSpam ? '⚠  Spam / Phishing Detected' : '✔  Looks Legitimate';
    const pp     = (data.prob_phishing * 100).toFixed(1) + '%';
    const pl     = (data.prob_legit    * 100).toFixed(1) + '%';

    document.getElementById('verdictText').textContent = label;
    document.getElementById('verdictText').className   = 'verdict ' + cls;
    document.getElementById('probPhish').textContent   = pp;
    document.getElementById('probLegit').textContent   = pl;
    document.getElementById('barPhish').style.width    = pp;
    document.getElementById('barLegit').style.width    = pl;
    document.getElementById('result').style.display    = 'block';

    if (data.top_features && data.top_features.length) {
      const kl = document.getElementById('kwList');
      kl.innerHTML = '';
      data.top_features.forEach(f => {
        const chip = document.createElement('span');
        chip.className   = 'kw-chip';
        chip.textContent = f;
        kl.appendChild(chip);
      });
      document.getElementById('kw-section').style.display = 'block';
    }
  } catch (err) {
    alert('Request failed: ' + err);
  } finally {
    document.getElementById('analyzeBtn').disabled = false;
    document.getElementById('loader').classList.remove('active');
  }
}

function clearAll() {
  document.getElementById('emailInput').value = '';
  document.getElementById('result').style.display = 'none';
  document.getElementById('kw-section').style.display = 'none';
}

document.addEventListener('keydown', e => { if (e.ctrlKey && e.key === 'Enter') analyze(); });
</script>
</body>
</html>
"""

# ══════════════════════════════════════════════
# 5.  FLASK APP
# ══════════════════════════════════════════════

app = Flask(__name__)
MODEL_DATA = {}


def get_top_features(pipeline, text, n=15):
    """Return TF-IDF feature names that push toward the phishing class."""
    try:
        tfidf   = pipeline.named_steps["tfidf"]
        clf_raw = pipeline.named_steps["clf"]

        if hasattr(clf_raw, "calibrated_classifiers_"):
            clf = clf_raw.calibrated_classifiers_[0].estimator
        elif hasattr(clf_raw, "estimator"):
            clf = clf_raw.estimator
        else:
            clf = clf_raw

        if not hasattr(clf, "coef_"):
            return []

        coef = clf.coef_.ravel()
        vec  = tfidf.transform([clean_text(text)])
        feat_names = np.array(tfidf.get_feature_names_out())
        nonzero    = vec.nonzero()[1]
        scores     = np.array(vec[0, nonzero].toarray()[0]) * coef[nonzero]
        top_idx    = np.argsort(scores)[::-1][:n]
        return [feat_names[nonzero[i]] for i in top_idx if scores[i] > 0]
    except Exception:
        return []


@app.route("/")
def index():
    return render_template_string(HTML_PAGE, model_info=MODEL_DATA.get("info", {}))


@app.route("/predict", methods=["POST"])
def predict():
    try:
        text = request.json.get("text", "").strip()
        if not text:
            return jsonify({"error": "Empty input"}), 400

        pipe  = MODEL_DATA["pipeline"]
        proba = pipe.predict_proba([text])[0]
        label = int(np.argmax(proba))

        return jsonify({
            "label":         label,
            "verdict":       "phishing" if label == 1 else "legit",
            "prob_legit":    round(float(proba[0]), 4),
            "prob_phishing": round(float(proba[1]), 4),
            "top_features":  get_top_features(pipe, text),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ══════════════════════════════════════════════
# 6.  ENTRY POINT
# ══════════════════════════════════════════════

def main():
    if os.path.exists(MODEL_PATH):
        print(f"[model] Loading saved model from '{MODEL_PATH}' …")
        with open(MODEL_PATH, "rb") as f:
            saved = pickle.load(f)
        pipe     = saved["pipeline"]
        accuracy = saved.get("accuracy", "N/A")
    elif os.path.exists(DATASET_PATH):
        pipe, accuracy = train(DATASET_PATH, MODEL_PATH)
    else:
        print(
            f"\n[!] Dataset not found at '{DATASET_PATH}'.\n"
            f"    Place 'completeSpamAssassin.csv' in the same folder as app.py.\n"
        )
        return

    tfidf = pipe.named_steps["tfidf"]
    try:
        vocab_size = f"{len(tfidf.vocabulary_):,}"
    except Exception:
        vocab_size = "N/A"

    MODEL_DATA["pipeline"] = pipe
    MODEL_DATA["info"] = {
        "classifier": "Logistic Regression" if CLASSIFIER == "lr" else "LinearSVC",
        "accuracy":   f"{float(accuracy)*100:.2f}%" if isinstance(accuracy, float) else str(accuracy),
        "vocab_size": vocab_size,
    }

    print("\n[app] Web server running → http://127.0.0.1:5000\n")
    app.run(debug=False, port=5000)


if __name__ == "__main__":
    main()
