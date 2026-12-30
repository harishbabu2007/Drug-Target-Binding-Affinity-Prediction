import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Dropout, Linear, ReLU, Sequential
from torch_geometric.nn import TransformerConv, global_max_pool, global_mean_pool


class MainNetwork(torch.nn.Module):
    def __init__(self, feature_size, edge_dim, protein_input_dim=320):
        super().__init__()

        # ligand branch
        hidden = 512

        self.transformer_conv1 = TransformerConv(
            feature_size,
            hidden,
            heads=3,
            concat=True,
            dropout=0.3,
            beta=True,
            edge_dim=edge_dim,
        )
        self.head_trans1 = Linear(hidden * 3, hidden)

        self.transformer_conv2 = TransformerConv(
            hidden,
            hidden,
            heads=3,
            concat=True,
            dropout=0.1,
            beta=True,
            edge_dim=edge_dim,
        )
        self.head_trans2 = Linear(hidden * 3, hidden)

        self.final_linear_ligand = Sequential(
            Linear(hidden * 2, 1024),
            BatchNorm1d(1024),
            ReLU(),
            Dropout(p=0.1),
            Linear(1024, 512),
            ReLU(),
            Dropout(p=0.1),
            Linear(512, hidden),
        )

        # ligand + protein together
        self.final_network_linear = Sequential(
            Linear(protein_input_dim + hidden, 1024),
            BatchNorm1d(1024),
            ReLU(),
            Dropout(p=0.1),
            Linear(1024, 512),
            BatchNorm1d(512),
            ReLU(),
            Dropout(p=0.1),
            Linear(512, 256),
            ReLU(),
            Linear(256, 64),
            BatchNorm1d(64),
            ReLU(),
            Dropout(p=0.1),
            Linear(64, 10),
            BatchNorm1d(10),
            ReLU(),
            Dropout(p=0.1),
            Linear(10, 1),
        )

    def forward(self, l_x, p_x, edge_attr, edge_index, batch_index):
        l_x = self.transformer_conv1(l_x, edge_index, edge_attr)
        l_x = F.relu(self.head_trans1(l_x))

        l_x = self.transformer_conv2(l_x, edge_index, edge_attr)
        l_x = F.relu(self.head_trans2(l_x))

        l_x = torch.cat(
            [global_mean_pool(l_x, batch_index), global_max_pool(l_x, batch_index)],
            dim=1,
        )
        l_x = F.relu(self.final_linear_ligand(l_x))

        x = torch.cat([l_x, p_x], dim=1)
        return self.final_network_linear(x)


def predict_batch(model, batch):
    # PyG flattens the 320-dim protein vectors, so reshape them to [batch, 320].
    proteins = batch.protein_embedding.view(batch.num_graphs, 320).float()
    out = model(
        batch.x.float(),
        proteins,
        batch.edge_attr.float(),
        batch.edge_index,
        batch.batch,
    )
    return out.view(-1)
