import pandas as pd

def load_data(path):
    """Load dataset from CSV file."""
    df = pd.read_csv(path)
    return df

def preprocess_data(df, features):
    """Select only the features needed for clustering."""
    return df[features]
