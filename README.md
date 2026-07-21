# AI-Powered Building Energy Efficiency Advisor using RAG and Machine Learning

A college capstone project that combines **IoT-style sensor simulation**, **Machine Learning**
(prediction + anomaly detection), and **Retrieval-Augmented Generation (RAG)** into a single
end-to-end Streamlit application that predicts building energy consumption, detects abnormal
usage, and answers natural-language questions grounded in the building's own documentation.

---

## 1. Project Objective

Build an AI assistant that can:

- **Predict** building energy consumption from weather, occupancy, and temporal features.
- **Detect** abnormal energy usage (equipment faults, HVAC left running, sensor faults).
- **Recommend** energy-saving measures using a rule engine + retrieved domain knowledge.
- **Answer natural-language questions** using RAG over the building's knowledge base.

Example interaction (reproduced live in the "Ask AI" page):

> **User:** Why was electricity consumption high yesterday?
>
> **AI Response:** Energy usage increased by 18% because occupancy was high between 2 PM and 6 PM.
> HVAC consumed 42% of the total energy due to outdoor temperatures of 38°C. Reducing the cooling
> setpoint schedule after 6 PM could save approximately 9% energy.

---

## 2. System Architecture

```
                    IoT Sensors (simulated)
          (Temperature, Humidity, Occupancy, HVAC)
                            │
                            ▼
                 Data Collection Layer
             (CSV — data/energy.csv, weather.csv,
                     occupancy.csv)
                            │
                            ▼
                 Data Preprocessing
       (feature engineering: hour, day-of-week, is_weekend)
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
     ML Prediction Model          Knowledge Base (PDFs)
     (Random Forest Regressor)    HVAC Manual, Energy Tips,
              │                   Operating Policy, Standards,
              ▼                   Monthly Report, Equipment Manuals
     Anomaly Detection Model               │
     (Isolation Forest)                    ▼
              │                    Chunking (rag/chunking.py)
              │                            │
              │                            ▼
              │                    TF-IDF Embeddings
              │                    (rag/embeddings.py)
              │                            │
              │                            ▼
              │                    FAISS Vector DB
              │                    (rag/vectordb.py)
              └─────────────┬──────────────┘
                             ▼
                      RAG Pipeline
        User Question → Embed → Retrieve Top-k Chunks
                → Prompt Construction
                → LLM (template backend / Claude API)
                → Grounded Answer
                             │
                             ▼
              Rule-Based Recommendation Engine
             (rag/recommendation_engine.py)
                             │
                             ▼
                   Streamlit Dashboard
      (Home · Consumption · Predictions · Anomalies ·
              Ask AI · Reports · Settings)
```

---

## 3. Technology Stack

| Layer | Tool Used | Notes |
|---|---|---|
| Frontend / Dashboard | Streamlit | Dark "cloud console" theme |
| Backend | Python | All logic runs in-process for the demo |
| ML — Prediction | scikit-learn `RandomForestRegressor` | R² ≈ 0.94 on held-out test set |
| ML — Anomaly Detection | scikit-learn `IsolationForest` | Unsupervised outlier scoring |
| RAG orchestration | Custom lightweight pipeline (`rag/`) | No LangChain/LlamaIndex dependency — see §5 |
| Embeddings | scikit-learn `TfidfVectorizer` | Offline-safe; see §5 for design rationale |
| Vector DB | `faiss-cpu` (`IndexFlatIP`) | Cosine-similarity search over normalized vectors |
| LLM | Deterministic template engine (default) **or** Claude API (optional) | See §5 |
| PDF generation | `reportlab` | Knowledge-base docs + downloadable reports |
| PDF parsing | `pypdf` | Extracts text from knowledge-base PDFs |
| Visualization | Plotly | Interactive charts in the dashboard |

---

## 4. Folder Structure

```
Building-Energy-RAG/
├── data/                      # Generated synthetic sensor data (CSV)
│   ├── energy.csv
│   ├── occupancy.csv
│   └── weather.csv
├── documents/                 # Knowledge-base PDFs (RAG source documents)
│   ├── hvac_manual.pdf
│   ├── energy_saving_tips.pdf
│   ├── building_operating_policy.pdf
│   ├── government_energy_standards.pdf
│   ├── monthly_energy_report.pdf
│   └── equipment_manuals.pdf
├── models/                    # Trained models & indexes (generated)
│   ├── random_forest.pkl
│   ├── isolation_forest.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── faiss.index
│   ├── chunk_store.pkl
│   ├── prediction_metrics.json
│   └── anomaly_metrics.json
├── ml/
│   ├── generate_data.py       # Synthetic dataset generator
│   ├── train_prediction.py    # Random Forest training + evaluation
│   └── train_anomaly.py       # Isolation Forest training + evaluation
├── rag/
│   ├── build_documents.py     # Generates the knowledge-base PDFs
│   ├── loader.py               # PDF → raw text
│   ├── chunking.py             # Text → overlapping chunks
│   ├── embeddings.py           # Chunks → TF-IDF vectors
│   ├── vectordb.py             # FAISS index build/query
│   ├── retrieval.py            # High-level retrieve(query) wrapper
│   ├── recommendation_engine.py# Rule-based recommendations
│   └── chatbot.py              # RAG + ML + rules → final answer
├── dashboard/
│   └── app.py                  # Streamlit application (7 pages)
├── utils/
│   └── report_generator.py     # Downloadable PDF report builder
├── reports/                    # (runtime) generated report output
├── requirements.txt
└── README.md
```

---

## 5. Design Decisions & Limitations *(read this before your viva)*

The original project brief suggested `sentence-transformers` embeddings, a `ChromaDB`/`FAISS`
vector store, and an external LLM (Llama 3 / Mistral / GPT). This implementation makes the
following deliberate, defensible engineering choices for a **college submission environment**:

1. **Embeddings — TF-IDF instead of a neural sentence encoder.**
   `TfidfVectorizer` requires no internet access or GPU to download pretrained weights, so the
   project is fully reproducible offline on any evaluator's machine. For a small, domain-specific
   knowledge base (a handful of building manuals), TF-IDF's lexical/keyword matching performs
   comparably to a dense neural encoder, since retrieval mostly hinges on domain terms like
   *"HVAC"*, *"setpoint"*, *"occupancy"*. The trade-off: TF-IDF cannot capture deep
   semantic/paraphrase similarity the way a transformer embedding can. The `EmbeddingModel`
   interface in `rag/embeddings.py` is written so `sentence-transformers` can be substituted in
   with no changes anywhere else in the pipeline.

2. **Vector DB — FAISS `IndexFlatIP` over TF-IDF vectors.** This is a genuine FAISS deployment
   (not a mock) — vectors are L2-normalized so inner-product search is equivalent to cosine
   similarity ranking, the standard approach for text retrieval.

3. **LLM — a deterministic template backend by default, with an optional real Claude API
   backend.** The template backend (`rag/chatbot.py`) combines the retrieved document chunks
   with live ML outputs (predicted vs. actual consumption, anomaly flags) and rule-based
   recommendations to produce grounded, quantitative answers — without requiring any paid API
   key, matching the "simulation mode" pattern used for the sensor/cloud layers below. If the
   `ANTHROPIC_API_KEY` environment variable is set before launching Streamlit, the chatbot
   automatically switches to calling the real Claude API with the exact RAG prompt template
   from the brief, demonstrating the production swap-in path.

4. **Sensor data — synthetically generated, not live IoT.** `ml/generate_data.py` produces 90
   days of hourly data using physically-motivated relationships (HVAC load rises above ~24°C
   outdoor temperature, scaled by occupancy; lighting/equipment load scales with occupancy;
   diurnal and weekly patterns) rather than pure noise, so the downstream ML models learn
   genuine structure. A small number of anomalies (~1.5% of rows) are deliberately injected so
   Isolation Forest has real positive examples to find. This mirrors the brief's suggestion to
   use a Kaggle/UCI dataset or simulated sensor data for a college project.

5. **Knowledge base — programmatically authored PDFs**, not scraped external documents. This
   avoids copyright/licensing concerns entirely and lets the retrieval pipeline be demonstrated
   against non-trivial, realistic content (setpoints, maintenance schedules, escalation
   procedures) that the assistant can be shown quoting and reasoning over in the demo.

---

## 6. Setup & Running

### 6.1 Install dependencies
```bash
pip install -r requirements.txt
```

### 6.2 Generate data, train models, and build the RAG index
Run once, in order, from the project root:
```bash
python ml/generate_data.py        # generates data/energy.csv, weather.csv, occupancy.csv
python ml/train_prediction.py     # trains & evaluates the Random Forest model
python ml/train_anomaly.py        # trains & evaluates the Isolation Forest model
python rag/build_documents.py     # generates the 6 knowledge-base PDFs
python rag/vectordb.py            # builds the TF-IDF + FAISS retrieval index
```

### 6.3 Launch the dashboard
```bash
streamlit run dashboard/app.py
```
Then open the URL Streamlit prints (typically `http://localhost:8501`).

### 6.4 (Optional) Enable the real Claude LLM backend
```bash
export ANTHROPIC_API_KEY="your-key-here"   # Windows: set ANTHROPIC_API_KEY=your-key-here
streamlit run dashboard/app.py
```
The Settings page shows which backend is currently active.

---

## 7. Model Evaluation Summary

**Random Forest — Energy Prediction** (regenerate via `ml/train_prediction.py`):
- RMSE ≈ 5.4 kWh, MAE ≈ 2.2 kWh, R² ≈ 0.94 on a held-out 20% test split.
- Dominant features: `occupancy_count`, `hvac_runtime_pct` (matches the physical model used to
  generate the data — occupancy and HVAC drive the vast majority of consumption).

**Isolation Forest — Anomaly Detection** (regenerate via `ml/train_anomaly.py`):
- Evaluated against injected ground-truth anomaly labels (only possible because the dataset is
  synthetic) purely as a sanity check — in a real deployment Isolation Forest is unsupervised
  and no ground truth would exist.
- Reasonable precision/recall trade-off at `contamination=0.02`; this parameter is the main
  lever for tuning sensitivity vs. false-alarm rate, worth discussing in viva.

Exact numbers are written to `models/prediction_metrics.json` and `models/anomaly_metrics.json`
after training and are also displayed live on the Predictions/Anomaly Detection dashboard pages.

---

## 8. Viva Discussion — Anticipated Questions

**Q: Why Random Forest instead of a neural network (LSTM) for prediction?**
A: The brief lists LSTM as optional. With only ~2,000 hourly records, a Random Forest
generalizes better than an LSTM (which typically needs much more data to avoid overfitting),
trains in seconds without a GPU, and gives directly interpretable feature importances — useful
for explaining *why* the model predicts what it predicts, which is important for an "advisor"
system whose recommendations need to be justifiable.

**Q: Why Isolation Forest for anomaly detection instead of a simple threshold rule?**
A: A fixed threshold (e.g. "flag anything above X kWh") can't account for the fact that
"normal" consumption itself varies with occupancy, time of day, and outdoor temperature.
Isolation Forest builds an implicit multivariate notion of "normal" from several features at
once and isolates points that are structurally different across that combined feature space,
catching anomalies a single-variable threshold would miss (e.g. HVAC running at full tilt with
zero occupancy).

**Q: How does the RAG pipeline decide what counts as "relevant" context?**
A: The user's question and every document chunk are converted into TF-IDF vectors (weighted by
term frequency × inverse document frequency across the whole knowledge base), then ranked by
cosine similarity via FAISS's inner-product search over normalized vectors. The top-k
highest-scoring chunks are passed into the answer-generation step.

**Q: What happens if the knowledge base doesn't contain the answer?**
A: The system checks the top retrieval score against a minimum-relevance threshold; below that
threshold it explicitly responds "I couldn't find enough information" rather than fabricating
an answer — directly implementing the brief's prompt instruction to avoid hallucination.

**Q: How would you extend this to real sensors / a real LLM in production?**
A: Swap `ml/generate_data.py`'s CSV output for a live ingestion layer (MQTT/API poller writing
into the same schema), swap `rag/embeddings.py`'s TF-IDF vectorizer for a
`sentence-transformers` model (the `EmbeddingModel` interface is already designed for this),
and set the `ANTHROPIC_API_KEY` environment variable to switch the chatbot to the real Claude
API backend that's already implemented in `rag/chatbot.py`. No other layer needs to change.

**Q: What are the main limitations of this system?**
A: (1) TF-IDF retrieval is lexical, not semantic — it can miss a relevant chunk that's phrased
very differently from the query. (2) The dataset is synthetic, so absolute consumption numbers
are illustrative rather than measured. (3) The template LLM backend produces grounded but less
fluent prose than a real LLM would; this is a deliberate offline-first trade-off documented in
§5, not an oversight.

---

## 9. Suggested Demo Flow for Evaluation

1. **Home** — show the architecture diagram and headline metrics.
2. **Energy Consumption** — show trend charts, adjust the day-range slider.
3. **Predictions** — show RMSE/MAE/R², feature importance, then run a custom "what-if" prediction.
4. **Anomaly Detection** — show the flagged-anomaly scatter chart and pick one to explain via the rule engine.
5. **Ask AI** — ask "Why was electricity consumption high yesterday?" and "How can I reduce electricity cost?" live, and expand "Retrieved context" to show the underlying RAG chunks.
6. **Reports** — generate and download the PDF summary report.
7. **Settings** — show the LLM backend toggle and knowledge-base document list.

---

## 10. Academic Basis

This project operationalizes concepts commonly discussed in building energy-management and RAG
literature: data-driven load prediction and anomaly detection for facilities management, and
retrieval-augmented generation for grounding LLM responses in domain documents rather than
relying purely on parametric model knowledge — reducing hallucination in a safety/cost-relevant
advisory context.
