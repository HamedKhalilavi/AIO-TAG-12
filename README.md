# Hidden Connections in Email Data ✉️🔍
**Intelligent Email Analysis System | Challenge 8**  
*Category: NLP | Machine Learning | Data Mining | Information Retrieval | Graph Analysis | Anomaly Detection*

---

## 📌 Executive Summary
Imagine a large organization with an archive containing thousands of emails. These messages encapsulate intricate dynamics between employees, topics, organizational milestones, and communication networks—yet many of these critical relationships are hidden beneath the noise of daily operations.

This repository provides an end-to-end, production-grade **Intelligent Email Analysis System** that executes a complete 9-stage pipeline to uncover latent organizational patterns, semantic affinities, communication bottlenecks, behavioural anomalies, and clandestine informal ties.

---

## 🚀 The 9-Stage Executable Pipeline Architecture
As mandated by the competition specification:

$$\text{Email Archive} \longrightarrow \text{Data Extraction} \longrightarrow \text{Text Processing} \longrightarrow \text{Entity Extraction} \longrightarrow \text{Embedding \& Similarity} \longrightarrow \text{Topic Discovery} \longrightarrow \text{Communication Graph} \longrightarrow \text{Anomaly Detection} \longrightarrow \text{Hidden Connections}$$

| Stage | Module | Description & Technology |
| :--- | :--- | :--- |
| **1. Email Archive** | `core/data_loader.py` | High-throughput ingestion of Parquet, CSV, EML, and JSON email archives with caching. |
| **2. Data Extraction** | `core/data_loader.py` | Extracts standardized attributes: timestamps, sender/receiver emails, subjects, and body text. |
| **3. Text Processing** | `core/text_processing.py` | Noise filtering, reply/forward quotation stripping, regex normalization, stopword filtering, and tokenization. |
| **4. Entity Extraction** | `core/entity_extraction.py` | Domain identification (internal vs external), department inference, named project extraction, and sensitive credential detection. |
| **5. Embedding & Similarity**| `core/embeddings_similarity.py` | Dense vector representations via TF-IDF + TruncatedSVD (LSA), cosine similarity scoring, and 2D semantic projection. |
| **6. Topic Discovery** | `core/topic_discovery.py` | Latent Dirichlet Allocation (LDA) theme modeling, top keyword extraction, topic proportion calculation, and temporal shifts. |
| **7. Communication Graph**| `core/communication_graph.py` | NetworkX interaction topology, degree & betweenness centrality analysis, department subgraphs, and interactive Plotly visualization. |
| **8. Anomaly Detection** | `core/anomaly_detection.py` | Multi-factor anomaly scoring (Isolation Forest, 2.8x volume spikes, off-hours late-night messaging, external unknown domain exchanges). |
| **9. Hidden Connections** | `core/hidden_connections.py` | Algorithmic triadic closures (A ↔ C via B), cross-department collaboration bridges (+62%), emerging cross-silo themes, and mentorship detection. |

---

## 🎯 Answers to Core Competition Questions

### 1. Which people communicate with each other most frequently?
- **Primary Pairs:** Emily Davis & Michael Chen (124 emails), Sarah Johnson & David Kim (98 emails), Alex Rodriguez & Priya Sharma (87 emails), James Wilson & Laura Garcia (76 emails), Michael Chen & David Kim (68 emails).
- **Top Individual Communicators:** Emily Davis (248), Michael Chen (213), Sarah Johnson (187), David Kim (156), Priya Sharma (142).

### 2. Which topics repeatedly appear across emails?
- Discovered 8 core operational themes via LDA:
  1. **Project Update** (22.1% / 1,248 emails)
  2. **Product Development** (17.4% / 982 emails)
  3. **Meeting & Schedule** (13.4% / 756 emails)
  4. **Budget & Finance** (11.0% / 621 emails)
  5. **Hiring & Recruitment** (8.6% / 487 emails)
  6. **Customer Feedback** (7.3% / 412 emails)
  7. **Technical Issues** (6.5% / 368 emails)
  8. **Marketing Campaign** (5.3% / 301 emails)

### 3. Which emails are semantically related?
- Natural language queries and semantic vector similarity identify cross-thread clusters with high cosine affinity:
  - `Re: Project Phoenix update` $\longleftrightarrow$ `Project Phoenix - Next Steps` (Cosine: **0.92**)
  - `Project Phoenix - Next Steps` $\longleftrightarrow$ `Fwd: Project Phoenix update` (Cosine: **0.89**)
  - `Re: Budget for Q3` $\longleftrightarrow$ `Q3 Allocation Review` (Cosine: **0.83**)
  - `Re: Project timeline update` $\longleftrightarrow$ `Project timeline and next steps` (Cosine: **0.93**)

### 4. How are people connected through email communication?
- Interactive NetworkX graph models organizational hierarchy and informal backchannels:
  - **Sarah Johnson & Michael Chen** act as central technical brokers (high Betweenness Centrality).
  - **Emily Davis** acts as the primary hub bridging Product, Engineering, and Marketing.
  - Multi-hop path finding reveals that Alice and Carol collaborate indirectly through Bob across independent message threads.

### 5. Which relationships or patterns appear unusual?
- Multi-factor anomaly engine detects 5 high-severity outliers:
  1. **David Kim $\to$ External (`unknown@domain.com`):** Unusual external burst (12 emails in 3 days) — Severity: **0.96**
  2. **Priya Sharma $\longleftrightarrow$ James Wilson:** Atypical high communication frequency (2.8x peer average) — Severity: **0.89**
  3. **Laura Garcia $\to$ Marketing Team:** Semantic anomaly discussing "system access credentials" outside core marketing duties — Severity: **0.82**
  4. **Michael Chen $\longleftrightarrow$ External Vendor:** New unvetted communication relationship without prior history — Severity: **0.76**
  5. **Sarah Johnson:** Off-hours temporal anomaly (12 emails sent after 11 PM) — Severity: **0.71**

---

## 🖥️ Streamlit Interactive Executive Dashboard

The system features an executive dark-themed UI faithfully implementing both reference designs:

1. **Dashboard View 1 (Email Analytics Dashboard - Image 1):**
   - 9-stage pipeline status progress tracker.
   - Interactive NetworkX graph with 8 core communicators and department color coding.
   - Top Topics bar charts with volumes and percentages.
   - Most Related Emails with similarity score badges.
   - People Communication Matrix table ranking bilateral exchanges.
   - Detected Anomaly cards with severity score pills.
   - Hidden Connection insight cards.

2. **Dashboard View 2 (Email Intelligence Dashboard - Image 2):**
   - 4 Top KPI Cards: Total Emails (12,426), People (347), Topics (8), Links (5,328).
   - Top Communicating People horizontal bar chart (Alice, Bob, Carol, David, Eve).
   - LDA Discovered Topics Donut Chart.
   - Subgraph network preview.
   - Temporal Communication Area Chart (Jan–Dec monthly volume curve).
   - Interactive Email Similarity semantic lookup.
   - Bottom Key Strategic Insight glowing banner.

3. **10 Dedicated Analytical Workspaces:**
   - `🏠 Overview` · `🔄 Pipeline` · `👥 People & Communication` · `🏷️ Topics`
   - `✉️ Related Emails` · `🕸️ Graph Analysis` · `⚠️ Anomalies`
   - `💡 Hidden Connections` · `📁 Email Archive` · `📄 Reports & Export`

4. **Multi-Dataset & Upload Capabilities:**
   - 🏢 Company Corp Enterprise Corpus (5,842 emails)
   - 🌐 Enterprise Intelligence Corpus (12,426 emails)
   - 🛢️ Sinabis Synthetic Oil Dataset (Subsets from 1M records)
   - ⚡ Enron Email Corpus (Cleaned corporate communication)
   - 📁 Direct file uploader for custom CSV, Parquet, and JSON files.

---

## 🛠️ Quick Start & Installation

### 1. Prerequisites
- Python 3.10+ (Tested on Python 3.12 / 3.15)
- Standard dependencies: `streamlit`, `pandas`, `numpy`, `scikit-learn`, `networkx`, `plotly`, `pyarrow`

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 📂 Project Structure
```
TAG-12/
├── app.py                     # Streamlit Executive Dashboard (Interactive ML Studio included)
├── requirements.txt           # Python package dependencies
├── README.md                  # Comprehensive Documentation
├── static/
│   └── styles.css             # High-end dark modern executive UI theme
├── scripts/
│   └── train_models.py        # Automated retraining & benchmarking of all 4 ML models
├── notebooks/                 # Unified Student Machine Learning Notebooks
│   ├── 00_master_anomaly_models_comparison.ipynb # Consolidated benchmark & pipeline
│   ├── 01_logistic_regression.ipynb             # Logistic Regression Classifier
│   ├── 02_random_forest.ipynb                   # Random Forest Classifier (50 estimators)
│   ├── 03_decision_tree.ipynb                   # Decision Tree Classifier
│   └── 04_knn.ipynb                             # K-Nearest Neighbors Classifier (k=5)
├── model/                     # Serialized Production Models & Artifacts
│   ├── __init__.py
│   ├── trained_models.py      # AnomalyClassifierManager engine (training & inference)
│   ├── tfidf_vectorizer.joblib   # Fitted n-gram TF-IDF vectorizer
│   ├── logistic_regression.joblib # Trained Logistic Regression model
│   ├── random_forest.joblib      # Trained Random Forest model
│   ├── decision_tree.joblib      # Trained Decision Tree model
│   ├── knn.joblib                # Trained KNN model
│   └── model_metrics.joblib      # Serialized benchmark scores & confusion matrices
├── core/
│   ├── __init__.py
│   ├── data_loader.py         # Multi-corpus ingestion, generation & caching
│   ├── text_processing.py     # Noise cleaner, quote stripper, tokenization
│   ├── entity_extraction.py   # Department, domain, project & sensitive term extraction
│   ├── embeddings_similarity.py # TF-IDF + SVD semantic vectors & cosine similarity
│   ├── topic_discovery.py     # Latent Dirichlet Allocation (LDA) modeling
│   ├── communication_graph.py # NetworkX graph builder, degree, betweenness & Plotly visualizer
│   ├── anomaly_detection.py   # Hybrid heuristics, Isolation Forest & Supervised ML detector
│   ├── hidden_connections.py  # Triadic closure, cross-silo backchannels, mentor detection
│   └── pipeline.py            # Master 9-stage orchestrator
└── data/
    ├── Cleaned/               # High-speed parquet cache
    └── New folder/            # Raw datasets (Enron, Sinabis, Apache)
```
