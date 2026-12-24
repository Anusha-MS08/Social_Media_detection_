from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import cosine_similarity

MODEL_PATH = Path("models/spam_model.joblib")
SAMPLE_CSV_PATH = Path("sample_posts.csv")

st.set_page_config(
    page_title="Social Media Trend & Spam Burst Detection",
    page_icon="📊",
    layout="wide"
)

st.title("Social Media Trend and Spam Burst Detection")
st.caption("Educational prototype for NLP spam filtering, topic clustering, and burst detection.")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

bundle = load_model()
if bundle is None:
    st.error("Model not found. Please train the model first by running: `python train_model.py` in your terminal.")
    st.stop()

model = bundle["model"]

def analyse(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str)
    
    # 1. Supervised Spam Prediction
    df["spam_prediction"] = model.predict(df["text"])
    prob = model.predict_proba(df["text"])
    classes = list(model.classes_)
    df["spam_score"] = prob[:, classes.index(1)] if 1 in classes else 0.0
    df["prediction"] = df["spam_prediction"].map({0: "Not spam-like", 1: "Potential spam"})
    
    # 2. Unsupervised Topic Clustering & Cosine Similarity
    df["topic_cluster"] = -1
    df["max_similarity"] = 0.0
    valid = df["text"].str.strip().ne("")
    texts = df.loc[valid, "text"]
    
    if len(texts) >= 2:
        vec = TfidfVectorizer(stop_words="english", max_features=5000)
        try:
            matrix = vec.fit_transform(texts)
            k = min(4, len(texts))
            if k >= 2 and matrix.shape[1] > 0:
                km = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=10)
                df.loc[valid, "topic_cluster"] = km.fit_predict(matrix)
            sim = cosine_similarity(matrix)
            sim.fill_diagonal(0)
            df.loc[valid, "max_similarity"] = sim.max(axis=1)
        except Exception as e:
            st.warning(f"Clustering note: {e}")
            
    # 3. Burst Detection via 10-Minute Rolling Bins
    if "created_utc" in df.columns:
        timestamps = pd.to_datetime(df["created_utc"], errors="coerce", utc=True)
        bins = timestamps.dt.floor("10min")
        counts = bins.value_counts()
        threshold = max(5, int(counts.median() * 2)) if len(counts) > 0 else 5
        df["posts_in_10min_bin"] = bins.map(counts)
        df["possible_burst"] = df["posts_in_10min_bin"].fillna(0) >= threshold
    else:
        df["possible_burst"] = False
        
    return df

tab1, tab2, tab3 = st.tabs(["Test a message", "Analyse CSV", "Algorithms & Ethics"])

with tab1:
    st.subheader("Test Individual Message")
    st.write("Enter any comment or post text below to evaluate it with the trained TF-IDF + Multinomial Naive Bayes classifier:")
    
    sample_text = "Click here to claim your free prize now!"
    text = st.text_area("Enter a post / comment:", sample_text, height=120)
    
    col_btn, _ = st.columns([1, 4])
    with col_btn:
        analyse_clicked = st.button("Analyse message", type="primary")
        
    if analyse_clicked:
        if not text.strip():
            st.warning("Please enter some text to analyse.")
        else:
            pred = int(model.predict([text])[0])
            probs = model.predict_proba([text])[0]
            classes = list(model.classes_)
            score = float(probs[classes.index(1)]) if 1 in classes else 0.0
            
            st.divider()
            if pred == 1:
                st.error(f"🚨 **Potential spam detected!** (Confidence score: {score:.1%})")
            else:
                st.success(f"✅ **Not spam-like.** (Spam confidence score: {score:.1%})")
            
            st.progress(score, text=f"Spam score: {score:.1%}")
            st.caption("ℹ️ *Notice: This score is a heuristic statistical estimation trained on comment text and does not constitute conclusive evidence of fraud.*")

with tab2:
    st.subheader("Batch Dataset Analysis & Burst Detection")
    st.write("Upload a CSV file containing a required `text` column. Optional columns: `created_utc` (ISO 8601 timestamps), `subreddit`, `author`.")
    
    col_upload, col_sample = st.columns([3, 1])
    with col_upload:
        uploaded = st.file_uploader("Choose CSV file", type=["csv"])
    with col_sample:
        st.write("Or use bundled demo:")
        use_sample = st.button("Load sample_posts.csv")
    
    df_to_process = None
    if uploaded is not None:
        try:
            df_to_process = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
    elif use_sample and SAMPLE_CSV_PATH.exists():
        df_to_process = pd.read_csv(SAMPLE_CSV_PATH)
        st.info("Loaded `sample_posts.csv`.")

    if df_to_process is not None:
        df = df_to_process.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]
        
        if "text" not in df.columns:
            st.error("Required column `text` not found. Please ensure your CSV has a column header named `text`.")
        else:
            with st.spinner("Analyzing posts, clustering topics, and evaluating bursts..."):
                result = analyse(df)
            
            st.success("Analysis complete!")
            
            # Key Metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Posts Analysed", len(result))
            m2.metric("Potential Spam", int((result["spam_prediction"] == 1).sum()))
            cluster_count = int(result.loc[result.topic_cluster >= 0, "topic_cluster"].nunique())
            m3.metric("Topic Clusters", cluster_count)
            burst_count = int(result["possible_burst"].sum()) if "possible_burst" in result.columns else 0
            m4.metric("Burst Flagged Posts", burst_count)
            
            st.divider()
            
            # Visualizations
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                counts = result["prediction"].value_counts().rename_axis("prediction").reset_index(name="posts")
                fig_spam = px.bar(
                    counts,
                    x="prediction",
                    y="posts",
                    color="prediction",
                    title="Spam vs Non-Spam Distribution",
                    color_discrete_map={"Potential spam": "#EF553B", "Not spam-like": "#00CC96"}
                )
                st.plotly_chart(fig_spam, use_container_width=True)
                
            with chart_col2:
                clusters = result[result.topic_cluster >= 0]["topic_cluster"].value_counts().rename_axis("cluster").reset_index(name="posts")
                if not clusters.empty:
                    clusters["cluster"] = "Cluster " + clusters["cluster"].astype(str)
                    fig_cluster = px.bar(
                        clusters,
                        x="cluster",
                        y="posts",
                        color="cluster",
                        title="Posts per Topic Cluster (MiniBatchKMeans)",
                        color_discrete_sequence=px.colors.qualitative.Plotly
                    )
                    st.plotly_chart(fig_cluster, use_container_width=True)
                else:
                    st.info("Not enough text data to form clusters.")
            
            # Bursts Section
            if "created_utc" in result.columns:
                st.subheader("⚠️ High-Volume Burst Windows (10-minute Bins)")
                burst_df = result[result["possible_burst"]]
                if not burst_df.empty:
                    st.dataframe(burst_df[["created_utc", "text", "prediction", "posts_in_10min_bin"]], use_container_width=True)
                    st.caption("Threshold: flagged if posts in a 10-minute floor bin >= max(5, 2x median volume).")
                else:
                    st.info("No 10-minute burst thresholds exceeded in this dataset.")
            
            st.subheader("Complete Analysis Results")
            st.dataframe(result, use_container_width=True)
            
            st.download_button(
                label="📥 Download results CSV",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="analysis_results.csv",
                mime="text/csv"
            )

with tab3:
    st.subheader("Methodology, Algorithms & Educational Ethics")
    
    st.markdown("""
    ### 1. Algorithms & Techniques
    * **TF-IDF (Term Frequency-Inverse Document Frequency):** Converts raw text into numerical feature vectors by weighting words that are frequent in a document but rare across the entire corpus. Uses unigrams and bigrams (`ngram_range=(1, 2)`).
    * **Multinomial Naive Bayes (MNB):** Supervised probabilistic classifier using Bayes' Theorem with Laplacian smoothing (`alpha=0.5`). Well-suited for discrete word counts and bag-of-words / TF-IDF representations.
    * **Cosine Similarity:** Measures the cosine of the angle between two multi-dimensional TF-IDF vectors, capturing semantic and lexical near-duplicates regardless of document length.
    * **MiniBatchKMeans:** Fast, scalable unsupervised clustering that assigns posts to topic clusters without requiring pre-labeled categories.
    * **Burst Detection:** Aggregates posts into 10-minute time floor windows (`dt.floor('10min')`) and identifies statistical surges exceeding 2x the median post rate (or minimum baseline of 5).

    ### 2. Dataset Context & Ethical Disclaimers
    * **Dataset Source:** This prototype is trained on the **UCI YouTube Spam Collection** (comments from top YouTube videos including Psy, Katy Perry, LMFAO, Eminem, and Shakira).
    * **Cross-Platform Caveat:** Content style, jargon, and spam mechanics on YouTube comments differ from platforms like Reddit, Twitter/X, or Discord. Performance may vary when applied to other domains without fine-tuning.
    * **API Compliance:** This application operates on offline CSV files. Any integration with live platforms must comply with terms of service and developer API rules.
    * **Not Proof of Fraud:** Statistical model predictions should serve as exploratory flags for human moderation review, not definitive proof of malicious activity or fraud.
    """)
