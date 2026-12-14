# PolicyLens: read any privacy policy in seconds

Almost nobody reads privacy policies. They are long, vague and written by lawyers, so people agree to location tracking and ad sharing without knowing it.

PolicyLens reads the policy for you. Paste any privacy policy and you get:

- **A one-screen privacy label:** what they collect, what they share and with whom, why they use it, your choices, your rights, how long they keep it.
- **Risk flags:** sharing data for advertising, collecting your location or payment details, letting other companies track you with cookies, and silence on deletion rights or how long data is kept.
- **Evidence for every line.** Each line points at the paragraph behind it, so you can check the claim instead of trusting the model. Lines the policy says it does *not* do are shown as a "no".
- **Answers to your questions,** like "can I delete my account?", by pointing at the exact sentences that answer, or saying the policy may not cover it.

No large language model is involved: two small, fast models whose every output points at the text behind it.

## Try it in the browser

`make web` starts a Mac-style website on http://localhost:7860, and the `Dockerfile` runs it as a Hugging Face Docker Space. Pick one of three made-up sample policies (a notes app, a shop, a fitness app) or paste a real one. The text is analysed in memory and never stored.

## Results, on policies the models never saw

**Tagging paragraphs** (PolicyQA, built on the OPP-115 corpus of 115 real website policies labelled by legal experts). Trained on 75 policies, thresholds tuned on 20, tested once on 20 others (497 paragraphs):

| | F1 |
|---|---|
| 9 practice categories, average | **0.759** |
| 24 details (data type, purpose, recipient, choice type...), average | 0.674 |
| All labels together (micro) | 0.716 |

Best categories: Do Not Track 0.923, Policy Change 0.875, International and Specific Audiences 0.863. Weakest: Data Retention 0.511, User Choice/Control 0.635.

**Answering questions** (PrivacyQA: 1,750 questions about 35 mobile-app policies, every sentence judged by legal experts). Trained on 27 policies, tested on 400 questions about 8 others:

| | PolicyLens | Keyword search (BM25) |
|---|---|---|
| First sentence answers it (366 answerable questions) | **35.0%** | 30.9% |
| An answer is in the top 3 | **60.9%** | 54.4% |
| F1 against the closest expert, the dataset's standard score | **0.270** | 0.170 (top 1) |

Saying "no answer" every time scores 0.247 F1 on the same test, because experts often find no answer, so the model's 0.270 is a modest gain. Experts themselves often disagree on which sentences answer a question.

## How it works

1. **Split** the policy into paragraphs, or groups of three sentences when it has no blank lines.
2. **Tag** each paragraph with a multi-label classifier: TF-IDF word and character n-grams, one logistic regression per label, and a decision threshold tuned per label on the dev policies (rare labels need a lower bar).
3. **Build the label.** For each line, the paragraph with the highest probability becomes its evidence. Each risk flag needs a supporting paragraph, or is raised because the policy says nothing (no deletion rights, no retention period).
4. **Answer questions** with a LightGBM ranker over every (question, sentence) pair. Its features:
   - lexical match: BM25 within the policy, rank and score relative to the best sentence, word and character TF-IDF cosine, question-word coverage;
   - topic agreement: a classifier trained on PolicyQA questions predicts the question's category, compared with the sentence's categories from the tagger, so "who do you share my data with?" prefers third-party sharing sentences even when the words differ;
   - learned word pairs: a logistic model over hashed (question word, sentence word) pairs from expert labels, so "delete" can match "erase", scored out-of-fold during training to avoid leakage;
   - answerability: how well the best sentence in the whole policy matches, so the model can say the policy may not answer.

   The probability threshold and the number of sentences returned are chosen by grouped cross-validation on the training policies only.

## Honest limits

- A line on the label can be wrong, which is why every line shows its evidence. Data retention is the weakest category.
- Negation is detected per paragraph: a paragraph that says "we do not sell your data, but we use service providers" marks its sharing lines as a "no".
- The sample policies on the website are made up. The models were trained on real ones.
- It is a reading aid, not legal advice.

## Run it

```bash
pip install -r requirements.txt
make test        # 7 tests, using the saved model in artifacts/
make web         # the website at http://localhost:7860
make train       # downloads PolicyQA and PrivacyQA (about 95 MB), retrains both models, rewrites results/eval.json
```

`requirements-web.txt` pins the library versions the saved model was trained with (Python 3.13).

## What each file does

| File | What it does |
|---|---|
| `src/policylens/data.py` | Downloads and loads PolicyQA and PrivacyQA, turns annotations into paragraph labels |
| `src/policylens/tagger.py` | Multi-label paragraph tagger with per-label thresholds |
| `src/policylens/qa.py` | BM25, learned word pairs and the LightGBM sentence ranker |
| `src/policylens/label.py` | Builds the privacy label, risk flags and evidence |
| `src/policylens/service.py` | Loads the saved models and serves labels and answers |
| `experiments/run_eval.py` | Trains both models and writes `results/eval.json` and `artifacts/policylens.pkl` |
| `web/` | The website: `server.py` (FastAPI) and `static/` (HTML, CSS, JavaScript, no outside assets) |
| `samples/` | Three made-up policies for the demo |

## Data

- PolicyQA (Ahmad et al., 2020) and PrivacyQA (Ravichander et al., EMNLP 2019), downloaded from the authors' GitHub repositories. PolicyQA is built on the OPP-115 corpus (Wilson et al., ACL 2016). Check each dataset's license before any commercial use.
- Raw data is not stored in this repository; `make train` downloads it.

## License

MIT, for the code.
