import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

# ==================== GNN MODULE ====================
class GNNEncoder(nn.Module):
    """Graph Neural Network for spatial feature extraction"""
    def __init__(self, in_channels, hidden_channels=64, out_channels=32, num_layers=3):
        super(GNNEncoder, self).__init__()
        
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # First layer
        self.convs.append(GCNConv(in_channels, hidden_channels))
        self.batch_norms.append(nn.BatchNorm1d(hidden_channels))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels))
        
        # Output layer
        self.convs.append(GCNConv(hidden_channels, out_channels))
        
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Final layer (no activation)
        x = self.convs[-1](x, edge_index)
        return x


# ==================== TABTRANSFORMER MODULE ====================
class TabTransformer(nn.Module):
    """Transformer for tabular features"""
    def __init__(self, num_continuous, num_categories, category_dims, 
                 d_model=64, nhead=4, num_layers=3, dim_feedforward=128):
        super(TabTransformer, self).__init__()
        
        self.num_continuous = num_continuous
        self.num_categories = num_categories
        
        # Embedding for categorical features
        self.category_embeddings = nn.ModuleList([
            nn.Embedding(num_classes, d_model) 
            for num_classes in category_dims
        ])
        
        # Linear projection for continuous features
        self.continuous_projection = nn.Linear(num_continuous, d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_projection = nn.Linear(d_model, d_model)
        
    def forward(self, x_continuous, x_categorical):
        """
        x_continuous: [batch, num_continuous]
        x_categorical: [batch, num_categories]
        """
        # Embed categorical features
        cat_embeddings = []
        for i, embedding in enumerate(self.category_embeddings):
            cat_embeddings.append(embedding(x_categorical[:, i]))
        
        # Stack categorical embeddings
        cat_embeds = torch.stack(cat_embeddings, dim=1)  # [batch, num_cat, d_model]
        
        # Project continuous features
        cont_embeds = self.continuous_projection(x_continuous).unsqueeze(1)  # [batch, 1, d_model]
        
        # Concatenate continuous and categorical
        all_embeds = torch.cat([cont_embeds, cat_embeds], dim=1)  # [batch, 1+num_cat, d_model]
        
        # Apply transformer
        transformer_out = self.transformer(all_embeds)  # [batch, 1+num_cat, d_model]
        
        # Pool (mean over sequence)
        pooled = transformer_out.mean(dim=1)  # [batch, d_model]
        
        # Output projection
        output = self.output_projection(pooled)
        return output


# ==================== HYBRID MODEL ====================
class GNN_TabTransformer_Hybrid(nn.Module):
    """Hybrid model combining GNN and TabTransformer"""
    def __init__(self, gnn_in_channels, num_continuous, num_categories, category_dims,
                 gnn_hidden=64, gnn_out=32, tab_d_model=64, output_dim=1, num_classes=4):
        super(GNN_TabTransformer_Hybrid, self).__init__()
        
        # GNN for spatial features
        self.gnn = GNNEncoder(gnn_in_channels, gnn_hidden, gnn_out)
        
        # TabTransformer for tabular features
        self.tabtransformer = TabTransformer(
            num_continuous, num_categories, category_dims,
            d_model=tab_d_model, nhead=4, num_layers=3
        )
        
        # Fusion MLP
        fusion_input_dim = gnn_out + tab_d_model
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # Task-specific heads
        self.regression_head = nn.Linear(64, output_dim)  # RSRP prediction
        self.classification_head = nn.Linear(64, num_classes)  # Signal quality
        
    def forward(self, x, edge_index, x_continuous, x_categorical):
        """
        x: Node features for GNN [num_nodes, features]
        edge_index: Graph structure [2, num_edges]
        x_continuous: Continuous features for TabTransformer [batch, num_cont]
        x_categorical: Categorical features for TabTransformer [batch, num_cat]
        """
        # GNN pathway
        gnn_out = self.gnn(x, edge_index)
        
        # TabTransformer pathway
        tab_out = self.tabtransformer(x_continuous, x_categorical)
        
        # Fusion
        combined = torch.cat([gnn_out, tab_out], dim=-1)
        fused = self.fusion(combined)
        
        # Predictions
        regression_pred = self.regression_head(fused)
        classification_logits = self.classification_head(fused)
        
        return regression_pred, classification_logits


# ==================== FEATURES & CONSTRUCTION ====================
# Node feature layout produced by build_graph.py (graph_data["x"], 12 columns):
#   0 RSRP | 1 RSRQ  2 SNR  3 RSSI  4 CQI  5 DL_bitrate  6 UL_bitrate  7 Speed
#   8 CellID  9 NetworkMode  10 mobility_type (encoded) | 11 distance_from_ref
# RSRP (column 0) is the prediction target and is never used as an input.
CATEGORICAL = slice(8, 11)


def kpi_features(x):
    """KPI model inputs: RSRQ, SNR, RSSI, CQI, bitrates, speed, distance + categoricals."""
    cont = torch.cat([x[:, 1:8], x[:, 11:12]], 1)
    return cont, x[:, CATEGORICAL].long()


def spatial_features(x, y, observed):
    """Spatial model inputs: speed, distance, and RSRP only where `observed` (training nodes)."""
    obs = torch.where(observed.view(-1, 1), y, torch.zeros_like(y))
    cont = torch.cat([x[:, 7:8], x[:, 11:12], obs, observed.float().view(-1, 1)], 1)
    return cont, x[:, CATEGORICAL].long()


def build_model(num_continuous, x_categorical, num_classes=4):
    """Hybrid model sized for the given continuous width and categorical cardinalities."""
    dims = [int(x_categorical[:, i].max()) + 1 for i in range(x_categorical.shape[1])]
    return GNN_TabTransformer_Hybrid(
        gnn_in_channels=num_continuous + x_categorical.shape[1],
        num_continuous=num_continuous,
        num_categories=x_categorical.shape[1],
        category_dims=dims,
        num_classes=num_classes,
    )
