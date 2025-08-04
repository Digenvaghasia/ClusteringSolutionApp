from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def train_kmeans(data, n_clusters=3):
    """Standardize data and run KMeans."""
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)
    model = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = model.fit_predict(scaled_data)
    return clusters, model
