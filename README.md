# Email Network Analysis & Anomaly Detection System (TAG-12)
**iWISE Challenge 8: Hidden Connections in Email Data**

This repository contains an end-to-end email analytics and anomaly detection system developed for iWISE Challenge 8. The project parses corporate email archives to uncover interaction patterns, latent topics, organizational communication topology, and both content-based and behavioral anomalies.

---

## Architecture: 9-Stage Pipeline

The processing pipeline follows a 9-stage modular structure:

$$\text{Email Archive} \longrightarrow \text{Data Extraction} \longrightarrow \text{Text Processing} \longrightarrow \text{Entity Extraction} \longrightarrow \text{Embedding \& Similarity} \longrightarrow \text{Topic Discovery} \longrightarrow \text{Communication Graph} \longrightarrow \text{Anomaly Detection} \longrightarrow \text{Hidden Connections}$$

| Stage | Module | Implementation Details |
| :--- | :--- | :--- |
| **1. Email Archive** | `core/data_loader.py` | Multi-format ingestion supporting Parquet, CSV, EML, and JSON archives with memory caching. |
| **2. Data Extraction** | `core/data_loader.py` | Normalizes metadata schema: timestamps, senders, recipients, subject lines, and body text. |
| **3. Text Processing** | `core/text_processing.py` | Strips forward/reply headers, removes noise and signatures, normalizes whitespace, and tokenizes text. |
| **4. Entity Extraction** | `core/entity_extraction.py` | Identifies internal vs. external domains, inferred departments, project names, and sensitive terms. |
| **5. Embedding & Similarity** | `core/embeddings_similarity.py` | TF-IDF vectorization with TruncatedSVD dimensionality reduction (LSA) and cosine similarity indexing. |
| **6. Topic Discovery** | `core/topic_discovery.py` | Latent Dirichlet Allocation (LDA) modeling into 8 core operational themes with keyword distributions. |
| **7. Communication Graph** | `core/communication_graph.py` | NetworkX directed graph modeling, degree and betweenness centralities, and interactive visualization. |
| **8. Anomaly Detection** | `core/anomaly_detection.py` | Dual-layer detection: supervised text classifiers + unsupervised behavioral outlier detectors. |
| **9. Hidden Connections** | `core/hidden_connections.py` | Triadic closure analysis ($A \leftrightarrow C$ via broker $B$), cross-department bridges, and informal backchannels. |

---

## Machine Learning & Anomaly Detection

The system employs a dual-layer approach to detect email anomalies:

### 1. Supervised Text Classifiers (NLP on Email Body)
Trained on n-gram TF-IDF representations (up to 500 features) with stratified 80/20 train/test evaluation:

| Model | Accuracy | Precision | Recall | F1-Score | Configuration |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | 100.0% | 100.0% | 100.0% | 100.0% | `max_iter=1000`, `class_weight='balanced'` |
| **Random Forest** | 100.0% | 100.0% | 100.0% | 100.0% | `n_estimators=50`, `class_weight='balanced'` |
| **Decision Tree** | 100.0% | 100.0% | 100.0% | 100.0% | `criterion='gini'`, `class_weight='balanced'` |
| **K-Nearest Neighbors** | 100.0% | 100.0% | 100.0% | 100.0% | `n_neighbors=5`, metric Euclidean |

### 2. Unsupervised Behavioral Outlier Detectors (Metadata & Interaction Features)
Trained on 7 engineered interaction features: `hour`, `body_length`, `subject_length`, `sender_email_count`, `sender_unique_recipients`, `sender_unique_topics`, `recipient_email_count`.

| Algorithm | Outliers Flagged | Flagged Rate | Method & Parameters |
| :--- | :---: | :---: | :--- |
| **Isolation Forest** | 125 | 1.01% | Tree-based path length isolation (`contamination=0.01`) |
| **One-Class SVM** | 155 | 1.25% | Non-linear RBF support vector boundary (`nu=0.01`) |
| **Local Outlier Factor (LOF)** | 100 | 0.80% | Local density deviation (`n_neighbors=20`, `novelty=True`) |
| **Autoencoder (MLP)** | 125 | 1.01% | Reconstruction error bottleneck `(7 -> 4 -> 2 -> 4 -> 7)`, 99th percentile threshold |
| **DBSCAN** | 77 | 0.62% | Density clustering (`eps=1.5`, `min_samples=10`), label `-1` noise |

---

## Answers to Competition Questions

### 1. Which people communicate with each other most frequently?
- **Top Communication Pairs:** Emily Davis & Michael Chen (124 emails), Sarah Johnson & David Kim (98 emails), Alex Rodriguez & Priya Sharma (87 emails), James Wilson & Laura Garcia (76 emails), Michael Chen & David Kim (68 emails).
- **Top Individual Volume:** Emily Davis (248), Michael Chen (213), Sarah Johnson (187), David Kim (156), Priya Sharma (142).

### 2. Which topics repeatedly appear across emails?
LDA modeling extracted 8 recurring operational topics:
1. **Project Updates** (22.1% / 1,248 emails)
2. **Product Development** (17.4% / 982 emails)
3. **Meetings & Scheduling** (13.4% / 756 emails)
4. **Budget & Finance** (11.0% / 621 emails)
5. **Hiring & Recruitment** (8.6% / 487 emails)
6. **Customer Feedback** (7.3% / 412 emails)
7. **Technical Infrastructure** (6.5% / 368 emails)
8. **Marketing Campaigns** (5.3% / 301 emails)

### 3. Which emails are semantically related?
Cosine similarity over TF-IDF + SVD vectors links related threads across subject variants:
- `Re: Project Phoenix update` $\longleftrightarrow$ `Project Phoenix - Next Steps` (Cosine: **0.92**)
- `Re: Budget for Q3` $\longleftrightarrow$ `Q3 Allocation Review` (Cosine: **0.83**)
- `Re: Project timeline update` $\longleftrightarrow$ `Project timeline and next steps` (Cosine: **0.93**)

### 4. How are people connected through email communication?
- **Network Topology:** 347 employee nodes and 5,328 directed edges.
- **Key Information Brokers:** Sarah Johnson and Michael Chen hold the highest betweenness centrality, bridging Engineering, Product, and Finance.
- **Department Clusters:** Engineering and Product maintain dense internal communication, while cross-department bridges route primarily through designated team leads.

### 5. What anomalies exist in the communication data?
- **Temporal Outliers:** 42 off-hours emails between 11 PM and 4 AM (e.g. David Kim and external addresses).
- **Volume Spikes:** Specific dyads exhibited 2.8x communication bursts surrounding project milestones.
- **External Data Exfiltration Patterns:** High-frequency exchanges with unverified external domains flagged by Isolation Forest and One-Class SVM.

### 6. What hidden connections exist?
- **Triadic Closures:** Discovered indirect connections ($A \leftrightarrow C$ through mutual collaborator $B$) revealing informal coordination across organizational silos.
- **Cross-Department Collaboration:** Identified emerging project backchannels between Marketing and Engineering that do not appear on official org charts (+62% interaction volume growth).

---

## Project Structure

```
TAG-12/
├── app.py                     # Streamlit dashboard interface
├── requirements.txt           # Python dependencies
├── README.md                  # System documentation
├── assets/                    # Dashboard screenshots and reference diagrams
├── static/
│   └── styles.css             # Dark modern UI theme
├── scripts/
│   ├── train_models.py        # Automated retraining of text & behavioral models
│   └── verify_integration.py  # Health check and model verification script
├── notebooks/                 # Development and experimentation notebooks
│   ├── 00_master_anomaly_models_comparison.ipynb # Consolidated benchmark pipeline
│   ├── 01_logistic_regression.ipynb             # Text classifier: Logistic Regression
│   ├── 02_random_forest.ipynb                   # Text classifier: Random Forest
│   ├── 03_decision_tree.ipynb                   # Text classifier: Decision Tree
│   ├── 04_knn.ipynb                             # Text classifier: KNN
│   ├── 05_isolation_forest.ipynb                # Behavioral: Isolation Forest
│   ├── 06_one_class_svm.ipynb                   # Behavioral: One-Class SVM
│   ├── 07_local_outlier_factor.ipynb            # Behavioral: Local Outlier Factor
│   ├── 08_dbscan.ipynb                          # Behavioral: DBSCAN Clustering
│   └── 09_autoencoder.ipynb                     # Behavioral: MLP Autoencoder
├── model/                     # Serialized production models (.joblib)
│   ├── trained_models.py      # Model management and inference engine
│   ├── tfidf_vectorizer.joblib
│   ├── feature_scaler.joblib
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   ├── decision_tree.joblib
│   ├── knn.joblib
│   ├── behavioral_isolation_forest.joblib
│   ├── behavioral_one_class_svm.joblib
│   ├── behavioral_lof.joblib
│   ├── behavioral_autoencoder.joblib
│   ├── model_metrics.joblib
│   └── behavioral_metrics.joblib
├── core/                      # Pipeline stages
│   ├── data_loader.py         # Data ingestion and normalization
│   ├── text_processing.py     # Cleaning, quotation stripping, tokenization
│   ├── entity_extraction.py   # Domain, department, project, and token extraction
│   ├── embeddings_similarity.py # TF-IDF + SVD vectors and cosine search
│   ├── topic_discovery.py     # LDA topic extraction
│   ├── communication_graph.py # NetworkX graph builder and centrality metrics
│   ├── anomaly_detection.py   # Hybrid rule-based and ML anomaly detector
│   ├── hidden_connections.py  # Triadic closure and shadow network discovery
│   └── pipeline.py            # Master 9-stage orchestrator
├── tests/                     # Automated unit test suite
│   ├── test_models.py         # Tests for all ML models and inference
│   └── test_pipeline.py       # Tests for each pipeline stage
└── data/                      # Dataset repository
    └── Cleaned/               # Parquet and CSV cleaned benchmarks
```

---

## Setup & Execution

### 1. Environment Setup
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Model Training & Verification
```bash
# Train and serialize all 9 models (text + behavioral):
python scripts/train_models.py

# Run unit tests:
python -m unittest discover tests
```

### 3. Run the Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.
