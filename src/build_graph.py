import pandas as pd
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import networkx as nx
import os
from pathlib import Path as _P
import os as _os
_os.chdir(_P(__file__).resolve().parent.parent)  # run relative to repo root

class GraphBuilder:
    def __init__(self, data_path='data/processed/processed_5g_data.csv'):
        """Load preprocessed data"""
        self.df = pd.read_csv(data_path)
        print(f"✓ Loaded {len(self.df)} samples")
        
    def build_knn_graph(self, k=10):
        """
        Build k-nearest neighbor graph based on spatial proximity
        k: number of nearest neighbors
        """
        print(f"\n=== Building KNN Graph (k={k}) ===")
        
        # Extract spatial coordinates
        coords = self.df[['Longitude', 'Latitude']].values
        
        # Build KNN index
        nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='ball_tree').fit(coords)
        distances, indices = nbrs.kneighbors(coords)
        
        # Create edge list (exclude self-loops)
        edge_index = []
        edge_attr = []  # Edge features (distance)
        
        for i in range(len(coords)):
            for j, neighbor_idx in enumerate(indices[i][1:]):  # Skip first (self)
                edge_index.append([i, neighbor_idx])
                edge_attr.append(distances[i][j+1])
        
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float).view(-1, 1)
        
        print(f"  ✓ Created {edge_index.shape[1]} edges")
        print(f"  ✓ Average degree: {edge_index.shape[1] / len(coords):.2f}")
        
        return edge_index, edge_attr
    
    def prepare_node_features(self):
        """Extract node features for GNN"""
        print("\n=== Preparing Node Features ===")
        
        # Tabular features (normalized)
        feature_cols = [
            'RSRP', 'RSRQ', 'SNR', 'RSSI', 'CQI',
            'DL_bitrate', 'UL_bitrate', 'Speed',
            'CellID_encoded', 'NetworkMode_encoded',
            'mobility_type_encoded', 'distance_from_ref'
        ]
        
        # Filter existing columns
        available_cols = [col for col in feature_cols if col in self.df.columns]
        
        node_features = self.df[available_cols].values
        node_features = torch.tensor(node_features, dtype=torch.float)
        
        print(f"  ✓ Node features shape: {node_features.shape}")
        print(f"  ✓ Features: {available_cols}")
        
        return node_features, available_cols
    
    def prepare_labels(self):
        """Prepare target labels"""
        print("\n=== Preparing Labels ===")
        
        # Regression target: RSRP (signal strength)
        y_regression = self.df['RSRP'].values
        y_regression = torch.tensor(y_regression, dtype=torch.float).view(-1, 1)
        
        # Classification target: signal quality
        y_classification = self.df['signal_quality_encoded'].values
        y_classification = torch.tensor(y_classification, dtype=torch.long)
        
        print(f"  ✓ Regression labels (RSRP): {y_regression.shape}")
        print(f"  ✓ Classification labels: {y_classification.shape}")
        print(f"  ✓ Classes: {torch.unique(y_classification).tolist()}")
        
        return y_regression, y_classification
    
    def split_data(self, test_size=0.15, val_size=0.15):
        """Split into train/val/test sets"""
        print(f"\n=== Splitting Data (Train/Val/Test) ===")
        
        n_samples = len(self.df)
        indices = np.arange(n_samples)
        
        # First split: train+val vs test
        train_val_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=42
        )
        
        # Second split: train vs val
        train_idx, val_idx = train_test_split(
            train_val_idx, 
            test_size=val_size/(1-test_size),
            random_state=42
        )
        
        print(f"  ✓ Train: {len(train_idx)} samples ({len(train_idx)/n_samples*100:.1f}%)")
        print(f"  ✓ Val:   {len(val_idx)} samples ({len(val_idx)/n_samples*100:.1f}%)")
        print(f"  ✓ Test:  {len(test_idx)} samples ({len(test_idx)/n_samples*100:.1f}%)")
        
        # Create masks
        train_mask = torch.zeros(n_samples, dtype=torch.bool)
        val_mask = torch.zeros(n_samples, dtype=torch.bool)
        test_mask = torch.zeros(n_samples, dtype=torch.bool)
        
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True
        
        return train_mask, val_mask, test_mask
    
    def visualize_graph(self, edge_index, node_features, y_class, save_path='docs/graph_visualization.png', sample_ratio=0.05):
        """
        Visualize the generated graph with smart sampling
        sample_ratio: fraction of nodes to visualize (0.05 = 5%)
        """
        print(f"\n=== Visualizing Graph ===")
        
        total_nodes = len(node_features)
        n_sample = max(500, int(total_nodes * sample_ratio))  # At least 500 nodes
        n_sample = min(n_sample, total_nodes)  # Don't exceed total
        
        # Random sample of nodes
        np.random.seed(42)
        sampled_nodes = np.random.choice(total_nodes, n_sample, replace=False)
        node_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(sampled_nodes)}
        
        # Create NetworkX graph
        G = nx.Graph()
        G.add_nodes_from(range(n_sample))
        
        # Add edges (only between sampled nodes)
        edges = edge_index.t().numpy()
        edges_filtered = []
        for u, v in edges:
            if u in node_mapping and v in node_mapping:
                edges_filtered.append((node_mapping[u], node_mapping[v]))
        
        G.add_edges_from(edges_filtered)
        
        # Create visualization - Network topology only
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Color nodes by signal quality class
        node_colors = [y_class[i].item() for i in sampled_nodes]
        
        # Force-directed layout
        pos_spring = nx.spring_layout(G, k=1.5, iterations=50, seed=42)
        
        nx.draw_networkx_nodes(G, pos_spring, node_size=30, node_color=node_colors,
                               cmap='RdYlGn', alpha=0.8, ax=ax)
        nx.draw_networkx_edges(G, pos_spring, alpha=0.45, width=0.5, edge_color='gray', ax=ax)
        
        ax.set_title(f'Network Topology View\nAvg Degree: {2*len(edges_filtered)/n_sample:.1f}', 
                      fontsize=12, fontweight='bold')
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Visualization saved to {save_path}")
        print(f"  ✓ Sampled {n_sample} nodes ({n_sample/total_nodes*100:.1f}%) with {len(edges_filtered)} edges")
        plt.close()
    
    def create_graph_dataset(self, k=10, save_path='data/processed'):
        """
        Create complete graph dataset for GNN
        Returns: Dictionary with all graph components
        """
        print("="*60)
        print("GRAPH CONSTRUCTION PIPELINE")
        print("="*60)
        
        # Build graph structure
        edge_index, edge_attr = self.build_knn_graph(k=k)
        
        # Prepare features and labels
        node_features, feature_names = self.prepare_node_features()
        y_reg, y_class = self.prepare_labels()
        
        # Split data
        train_mask, val_mask, test_mask = self.split_data()
        
        # Create dataset dictionary
        graph_data = {
            'x': node_features,              # Node features [N, F]
            'edge_index': edge_index,        # Graph structure [2, E]
            'edge_attr': edge_attr,          # Edge features [E, 1]
            'y_regression': y_reg,           # RSRP targets [N, 1]
            'y_classification': y_class,     # Quality classes [N]
            'train_mask': train_mask,        # Train indices
            'val_mask': val_mask,            # Val indices
            'test_mask': test_mask,          # Test indices
            'feature_names': feature_names,  # Feature column names
            'num_nodes': len(node_features),
            'num_features': node_features.shape[1],
            'num_edges': edge_index.shape[1],
            'num_classes': len(torch.unique(y_class))
        }
        
        # Save graph data
        save_file = os.path.join(save_path, 'graph_data.pt')
        torch.save(graph_data, save_file)
        print(f"\n✓ Saved graph data to {save_file}")
        
        # Visualize graph
        self.visualize_graph(
            edge_index, 
            node_features, 
            y_class,
            save_path='docs/graph_visualization.png',
            sample_ratio=0.05  # 5% of 38610 = ~1930 nodes
        )
        
        # Print summary
        print("\n" + "="*60)
        print("✓ GRAPH CONSTRUCTION COMPLETE!")
        print("="*60)
        print(f"Nodes: {graph_data['num_nodes']}")
        print(f"Edges: {graph_data['num_edges']}")
        print(f"Features per node: {graph_data['num_features']}")
        print(f"Classes: {graph_data['num_classes']}")
        print(f"\nGraph data saved and ready for GNN training!")
        
        return graph_data


# ==== USAGE ====
if __name__ == "__main__":
    # Build graph
    builder = GraphBuilder('data/processed/processed_5g_data.csv')
    
    # Create graph with k=10 nearest neighbors (includes visualization)
    graph_data = builder.create_graph_dataset(k=10)
    
    # Verify data
    print("\n=== Verification ===")
    print(f"Node features shape: {graph_data['x'].shape}")
    print(f"Edge index shape: {graph_data['edge_index'].shape}")
    print(f"Labels shape: {graph_data['y_regression'].shape}")
    print(f"Train samples: {graph_data['train_mask'].sum().item()}")
    print(f"Val samples: {graph_data['val_mask'].sum().item()}")
    print(f"Test samples: {graph_data['test_mask'].sum().item()}")