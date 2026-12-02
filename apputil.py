import numpy as np
import seaborn as sns
from sklearn.cluster import KMeans
from time import time

# Define kmeans function and return the cluster centers and labels
def kmeans(X, k):
    km = KMeans(n_clusters = k, n_init = 'auto')
    km.fit(X)
    return km.cluster_centers_, km.labels_

# Load Diamonds Dataframe from Seaborn Globally
df_diamonds = sns.load_dataset("diamonds")

# Global Variable to hold all Numerical Columns from Diamonds Dataframe
nbr_columns = ["carat", "depth", "table", "price", "x", "y", "z"]

# Create a function that runs kmeans on a specified number of rows from the diamonds dataset (n) and the specified number of clusters (k)
def kmeans_diamonds(n, k):

    df = df_diamonds[nbr_columns][:n]
    
    centroids, labels = kmeans(df, k)

    return centroids, labels

def kmeans_timer(n = 1000, k = 5, n_iters = 5):

    runtime = []

    for row in range(n_iters):

        start = time()

        centroids, labels = kmeans_diamonds(n, k)

        t = time() - start

        runtime.append(t)

    return (sum(runtime) / len(runtime))