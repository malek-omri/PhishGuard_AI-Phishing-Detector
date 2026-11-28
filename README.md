# PhishGuard: AI-Powered Phishing Email Detector

PhishGuard classifies an email as **legitimate** or **spam / phishing** from its text. It combines **TF-IDF** features with a **Logistic Regression** classifier, trained on the SpamAssassin corpus, and is delivered as a small **Flask** web app that shows the verdict, the class probabilities and the keywords that drove the decision.

> Student project · Tunis Business School · Security course

---

## Features

- Text cleaning pipeline: HTML removal, URL / e-mail / number placeholders, punctuation removal
- TF-IDF vectorisation (unigrams + bigrams, 50,000 features) in a single scikit-learn `Pipeline`
- Two interchangeable classifiers: Logistic Regression (default) and calibrated LinearSVC
- Explainable output: the top suspicious keywords for each analysed email
- One-file web interface (paste an email, click **Analyze**, or press `Ctrl+Enter`)
- Model is trained once and cached in `phishing_model.pkl`

## Project structure

```
.
├── app.py                      # training, evaluation and Flask web app
├── completeSpamAssassin.csv    # dataset (columns: Body, Label)
├── phishing_model.pkl          # created automatically after the first run
└── README.md
```

## Dataset

- **Source:** Apache SpamAssassin public mail corpus (compiled CSV version)
- **Size:** 6,046 rows (6,045 usable: 4,150 legitimate, 1,895 spam)
- **Columns:** `Body` (email text), `Label` (0 = legitimate, 1 = spam/phishing)
- **Data quality:** 752 rows (12.4%) are exact duplicates; 5,292 unique emails remain

## Results

Stratified 80/20 split (`random_state=42`), spam class as the positive class.

**Original split (1,209 test emails)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 95.78% | 88.9% | 98.9% | 93.6% | 0.989 |
| LinearSVC (calibrated) | 96.11% | 90.1% | 98.4% | 94.1% | 0.994 |

**After removing duplicate emails (1,059 test emails)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 98.77% | 97.5% | 97.8% | 97.7% | 0.999 |
| LinearSVC (calibrated) | 99.06% | 98.2% | 98.2% | 98.2% | 0.9996 |

Logistic Regression uses balanced class weights, so it favours catching spam: on the original split it misses 4 spam emails but wrongly flags 47 legitimate ones.

## Limitations

- **Spam is not phishing.** The dataset is labelled spam vs. legitimate; targeted phishing was not part of the training data.
- **Old data.** The corpus dates from the early-to-mid 2000s and does not reflect modern campaigns.
- **Body text only.** Headers, attachments and the real destination of links are ignored.
- **Dataset artefacts.** Mailing-list traces (such as "wrote") influence the model, and duplicates inflate the original-split figures.
- **Not production-ready.** The model is stored with `pickle` (load only trusted files) and the app uses Flask's development server.

## Roadmap

- Train on a modern phishing dataset and evaluate on a time-separated test set
- Add URL and email-header features
- Cross-validation and hyper-parameter tuning
- Compare with Naive Bayes, gradient boosting and a transformer model
- Adjustable decision threshold and per-email explanations
- Production deployment (Gunicorn) and a browser / mail-client extension

## Tech stack

Python · scikit-learn · pandas · NumPy · Flask

## Authors

- [Your name], [Teammate names]

## License

[Add a licence, e.g. MIT, and check the licence of the dataset you downloaded.]
