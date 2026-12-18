"""Latent-space analysis: project learners into the classifier's hidden space,
find behavioural clusters, and check the classification boundary there."""
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score


def embed_learners(model, scaled_features):
    """32-d penultimate-layer activations for every learner."""
    model.eval()
    with torch.no_grad():
        embeddings = model.embed(torch.tensor(scaled_features, dtype=torch.float32)).numpy()
    return embeddings


def project_to_two_dimensions(embeddings):
    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(embeddings)
    return coordinates, pca


def find_behaviour_clusters(coordinates, number_of_clusters=3):
    kmeans = KMeans(n_clusters=number_of_clusters, n_init=10, random_state=42)
    cluster_ids = kmeans.fit_predict(coordinates)
    return cluster_ids, kmeans


def name_clusters_by_dropout(cluster_ids, labels):
    """Rank clusters by dropout rate and give them readable names."""
    dropout_rates = {}
    for cluster_number in np.unique(cluster_ids):
        dropout_rates[int(cluster_number)] = float(labels[cluster_ids == cluster_number].mean())
    ordered = sorted(dropout_rates, key=dropout_rates.get)
    names = ["Steady performers", "Wobbling learners", "Disengaging learners"]
    return {cluster_number: names[rank] for rank, cluster_number in enumerate(ordered)}, dropout_rates


def class_separation_in_latent_space(coordinates, labels):
    """How well do the two classes separate in the 2-D latent plane?

    * silhouette of the true labels (1 = perfectly separated, 0 = overlapping)
    * accuracy of a straight line (logistic regression) drawn in the plane
    * d-prime along PC1: distance between class means / pooled standard deviation
    """
    silhouette_for_labels = float(silhouette_score(coordinates, labels))
    line_model = LogisticRegression().fit(coordinates, labels)
    line_accuracy = float(line_model.score(coordinates, labels))
    first_axis = coordinates[:, 0]
    mean_gap = abs(first_axis[labels == 1].mean() - first_axis[labels == 0].mean())
    pooled_std = np.sqrt((first_axis[labels == 1].var() + first_axis[labels == 0].var()) / 2)
    return {"label_silhouette": round(silhouette_for_labels, 3),
            "straight_line_accuracy": round(line_accuracy, 3),
            "d_prime_pc1": round(float(mean_gap / pooled_std), 2)}, line_model
