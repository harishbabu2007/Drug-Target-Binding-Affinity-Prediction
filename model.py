import torch
from torch_geometric.nn import global_mean_pool, global_max_pool, TransformerConv
from torch.nn import Linear, ReLU, Sequential, Dropout, Conv1d, MaxPool1d, BatchNorm1d
import torch.nn.functional as F

class MainNetwork(torch.nn.Module):
    def __init__(self, feature_size, edge_dim):
        super(MainNetwork, self).__init__()

        ## Ligand STUFF
        embedding_size_ligand = 512

        self.transformer_conv1 = TransformerConv(feature_size, embedding_size_ligand, heads=3, concat=True, dropout=0.3, beta=True, edge_dim=edge_dim)
        self.head_trans1 = Linear(embedding_size_ligand * 3, embedding_size_ligand)

        self.transformer_conv2 = TransformerConv(embedding_size_ligand, embedding_size_ligand, heads=3, concat=True, dropout=0.1, beta=True, edge_dim=edge_dim)
        self.head_trans2 = Linear(embedding_size_ligand * 3, embedding_size_ligand)

        self.final_linear_ligand = Sequential(
            Linear(embedding_size_ligand*2, 1024),
            BatchNorm1d(1024),
            ReLU(),
            Dropout(p=0.1),
            Linear(1024, 512),
            ReLU(),
            Dropout(p=0.1),
            Linear(512, embedding_size_ligand)
        )

        #Protein Stuff
        protein_input_dim = 320

        # Finally Concatenation

        self.final_network_linear = Sequential(
            Linear(in_features=(protein_input_dim)+embedding_size_ligand, out_features=1024),
            BatchNorm1d(1024),
            ReLU(),
            Dropout(p=0.1),

            Linear(in_features=1024, out_features=512),
            BatchNorm1d(512),
            ReLU(),
            Dropout(p=0.1),

            Linear(in_features=512, out_features=256),
            # BatchNorm1d(512),
            ReLU(),
            # Dropout(p=0.1),

            Linear(in_features=256, out_features=64),
            BatchNorm1d(64),
            ReLU(),
            Dropout(p=0.1),

            Linear(in_features=64, out_features=10),
            BatchNorm1d(10),
            ReLU(),
            Dropout(p=0.1),

            Linear(in_features=10, out_features=1)
        )

    def forward(self, l_x, p_x, edge_attr, edge_index, batch_index):
        l_x = self.transformer_conv1(l_x, edge_index, edge_attr)
        l_x = F.relu(self.head_trans1(l_x))

        l_x = self.transformer_conv2(l_x, edge_index, edge_attr)
        l_x = F.relu(self.head_trans2(l_x))
 
        l_x = torch.cat([global_mean_pool(l_x, batch_index), global_max_pool(l_x, batch_index)], dim=1)
        l_x = F.relu(self.final_linear_ligand(l_x))

        x = torch.cat([l_x, p_x], dim=1)
        x = self.final_network_linear(x)
    
        return x







