# GreenSight UI: interactive demo

A small web app that shows the **GreenSight** framework working live. You pick a real shopping session
(or type your own values), click **Run Prediction**, and three modules run one after another:

1. **RISE** predicts how likely the visitor is to buy (CatBoost) and puts them in a HIGH, MEDIUM or LOW band.
2. **SHINE** shows *why*, as a SHAP chart of which features pushed the score up (green) or down (red).
3. **SAGE** recommends one action for the shop, written by a Llama language model, plus the estimated
   CO₂ saved (UN SDG 12).

The research code, full method and results are in the main repo:
**[tushaalgadiya-hue/greensight](https://github.com/tushaalgadiya-hue/greensight)**.

![GreenSight app](images/app_screenshot.png)

*A real "likely buyer" session from the dataset: 99.9% purchase intention, driven mostly by PageValues.
The advice is to skip the discount, because this visitor will buy anyway.*

---

## Why a UI?

The research pipeline prints numbers in a terminal. That is fine for a paper but hard to show to a
teacher, an interviewer or a shop owner. I built this so anyone can **see the whole idea in 10 seconds**:
change a value, for example drop PageValues to 0, and watch the score, the explanation and the advice
all change together. It also shows the main point of GreenSight: the advice comes from the same evidence
as the prediction.

---

## Try it

### Option 1: Google Colab (nothing to install)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tushaalgadiya-hue/greensight-ui/blob/main/Purchase_Intention_Prediction_Colab.ipynb)

Run the four cells from top to bottom. The last one prints a public link to the app (through a Cloudflare
tunnel). The link works while the Colab tab stays open.

### Option 2: on your own computer

```bash
git clone https://github.com/tushaalgadiya-hue/greensight-ui.git
cd greensight-ui
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The trained model is already in `models/`, so there is no training step.
To retrain (for example after changing settings), run `python train_and_save.py` first.

### Which language model writes the advice (SAGE)

The app tries these in order and shows which one it used under the recommendation:

1. **Groq (hosted Llama).** Used if a `GROQ_API_KEY` is set, as an environment variable or in
   `.streamlit/secrets.toml`. Groq gives free keys. Never commit the key.
2. **Ollama (local Llama 3.2).** Used if Ollama is running: install it from https://ollama.com, then run `ollama pull llama3.2`.
3. **A fixed rule-based message** for each band, so the demo never breaks, even offline.

The carbon number never comes from the language model. It is always `n × 2.4 kg`, with n = 2 / 1 / 0
for HIGH / MEDIUM / LOW.

---

## How it differs from the research pipeline

- It trains **only CatBoost** on the **same six features** (PageValues, Month, TrafficType, BounceRates,
  Administrative_Duration, ProductRelated) with the same steps: Isolation Forest (1%), stratified 80/20 split,
  SMOTE on training data only, learning rate 0.09, depth 8, 300 iterations, seed 42.
- It does **not standardise** the inputs. Tree splits don't depend on scale, so the model behaves the same,
  and the inputs and SHAP values stay in real units that people can read.
- Test result: **accuracy 0.892, ROC-AUC 0.92**, in line with the paper's CatBoost result (ROC-AUC 0.917).
- The six example sessions in the dropdown are **real rows from the dataset**, two per band.

## Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit app. Loads the saved model, runs RISE → SHINE → SAGE. |
| `train_and_save.py` | Trains CatBoost once and saves it, plus the example sessions, to `models/`. |
| `models/` | `rise_catboost.cbm` (model), `month_map.joblib`, `features.joblib`, `metrics.json`, `examples.json` |
| `Purchase_Intention_Prediction_Colab.ipynb` | Runs the app in Google Colab with a public link. |
| `online_shoppers_intention.csv` | The dataset (see below). |
| `.streamlit/config.toml` | Colours and theme. |
| `requirements.txt` | Python packages. |

## Dataset

[UCI Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
by Sakar, Polat, Katircioglu and Kastro (2019), DOI [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q).
It has 12,330 sessions and is shared under the CC BY 4.0 licence, which allows sharing with credit.

## Tools

Python, Streamlit, CatBoost, SHAP, Plotly, scikit-learn, imbalanced-learn, Groq / Ollama (Llama).

## Author

**Tushaal Gadiya**, B.Sc. Data Science, Christ University, Bengaluru ([GitHub](https://github.com/tushaalgadiya-hue)),
guided by **Dr. Dalvin Vinoth Kumar A**, Department of Statistics and Data Science, Christ University.
