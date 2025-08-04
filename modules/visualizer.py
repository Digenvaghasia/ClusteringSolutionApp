import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

def plot_clusters(df, clusters):
    """Visualize clusters in 2D."""
    df['Cluster'] = clusters
    plt.figure(figsize=(8,5))
    sns.scatterplot(x=df.iloc[:,0], y=df.iloc[:,1], hue=df['Cluster'], palette='Set2')
    st.pyplot(plt)
