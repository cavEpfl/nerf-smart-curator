import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from typing import List, Dict, Any, Tuple

class Selector:
    def __init__(self, n_selection=500):
        self.n_selection = n_selection

    def select(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Selects frames using K-Means clustering and Sharpness maximization.
        """
        n_frames = len(embeddings)
        n_clusters = min(self.n_selection, n_frames)
        
        print(f"Clustering {n_frames} frames into {n_clusters} clusters...")
        
        # Anomaly Detection (KNN Distance)
        nbrs = NearestNeighbors(n_neighbors=10).fit(embeddings)
        distances, _ = nbrs.kneighbors(embeddings)
        anomaly_scores = distances[:, -1]
        
        for i, meta in enumerate(metadata):
            meta['anomaly_score'] = float(anomaly_scores[i])
            meta['selected'] = False
        
        # Clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        selected_indices_set = set()
        
        # Select Sharpest per Cluster
        print("Selecting sharpest frame from each cluster...")
        for cluster_id in range(n_clusters):
            indices_in_cluster = np.where(cluster_labels == cluster_id)[0]
            
            if len(indices_in_cluster) == 0:
                continue
            
            # Find index with max sharpness within this cluster
            best_idx_in_cluster = -1
            max_sharpness = -1.0
            
            for idx in indices_in_cluster:
                score = metadata[idx]['sharpness']
                if score > max_sharpness:
                    max_sharpness = score
                    best_idx_in_cluster = idx
            
            if best_idx_in_cluster != -1:
                selected_indices_set.add(best_idx_in_cluster)
        
        # Finalize Selection
        selected_metadata = []
        for idx in selected_indices_set:
            metadata[idx]['selected'] = True
            selected_metadata.append(metadata[idx])
            
        # Sort by frame index
        selected_metadata.sort(key=lambda x: x['frame_idx'])
        
        print(f"Selected {len(selected_metadata)} frames.")
        
        return selected_metadata, metadata
