import streamlit as st
from modules.data_loader import load_data, preprocess_data
from modules.model_trainer import train_kmeans
from modules.visualizer import plot_clusters
from modules.utils import log_message, handle_error

st.set_page_config(page_title="Clustering Solution App", layout="centered")

st.title("Unsupervised Clustering App")
st.write("Upload a dataset and perform K-Means clustering.")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        df = load_data(uploaded_file)
        log_message("Dataset loaded successfully.")
        st.write("Preview of data:", df.head())
        
        features = st.multiselect("Select features for clustering", df.columns.tolist(), default=df.columns[:2].tolist())
        n_clusters = st.slider("Number of clusters", 2, 10, 3)
        
        if st.button("Run Clustering"):
            log_message(f"Running KMeans with {n_clusters} clusters.")
            data = preprocess_data(df, features)
            clusters, model = train_kmeans(data, n_clusters)
            st.write("Cluster Centers:", model.cluster_centers_)
            plot_clusters(data, clusters)
            st.success("Clustering complete.")
    except Exception as e:
        handle_error(e)
