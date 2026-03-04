from preprocessing.dataset import ProteinLigandDataset
import torch
from torch_geometric.data import DataLoader
from tqdm import tqdm
from model import MainNetwork
import numpy as np
from sklearn.metrics import f1_score, r2_score
import matplotlib.pyplot as plt
import uuid
import os  

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


if not os.path.exists('saved_models'):
    os.makedirs('saved_models')

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# --- Configuration ---
BATCH_SIZE = 256 
EPOCHS = 80


train_dataset = ProteinLigandDataset(root="data", filename="dtba_train_dataset.csv")
test_dataset = ProteinLigandDataset(root="data", filename="dtba_test_dataset.csv", test=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)

model = MainNetwork(
    feature_size=train_dataset[0].x.shape[1],
    edge_dim=train_dataset[0].edge_attr.shape[1]
)
model = model.to(device)

print("Number of tunable parameters: ", count_params(model))
print("Model architecture", model)

loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)

def train(epoch):
    model.train()
    running_loss = 0.0 
    
    for _, batch in enumerate(tqdm(train_loader, desc=f"Training Epoch {epoch}")):
        batch.to(device)

        optimizer.zero_grad()

        p = getattr(batch, "protein_embedding", None)
        p = p.to(device)

        num_graphs = int(batch.batch.max().item()) + 1
        p = p.view(num_graphs, -1)

        pred = model(batch.x.float(), p.float(), batch.edge_attr.float(), batch.edge_index, batch.batch)
        target = batch.y.view(-1, 1).float()

        loss = loss_fn(pred, target)

        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()

    return running_loss / len(train_loader)

def test(epoch):
    model.eval()
    running_loss = 0.0
    
    with torch.no_grad():
        for _, batch in enumerate(tqdm(test_loader, desc=f"Testing Epoch {epoch}")):
            batch.to(device)

            p = getattr(batch, "protein_embedding", None)
            p = p.to(device)

            num_graphs = int(batch.batch.max().item()) + 1
            p = p.view(num_graphs, -1)

            pred = model(batch.x.float(), p.float(), batch.edge_attr.float(), batch.edge_index, batch.batch)
            target = batch.y.view(-1, 1).float()
            
            loss = torch.sqrt(loss_fn(pred, target))
            running_loss += loss.item()

    return running_loss / len(test_loader)


def plot_metrics_x_epochs(x_value, y_values, label: str):
    plt.figure()
    plt.title(f'{label} analysis')
    plt.xlabel('Epochs')
    plt.ylabel(label)

    plt.plot(x_value, y_values)
    plt.savefig(f'./results/{label}_analysis_{str(uuid.uuid4())}.png')
    plt.show()


x_value_train = []
x_value_test = []
train_loss_list = []
test_loss_list = []


best_test_loss = float('inf') 

for epoch in range(EPOCHS):
    
    #Train
    avg_train_loss = train(epoch=epoch)
    x_value_train.append(epoch)
    train_loss_list.append(avg_train_loss)
    
    #Test
    avg_test_loss = test(epoch=epoch)
    x_value_test.append(epoch)
    test_loss_list.append(avg_test_loss)
    
    print(f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f}")

    # Save  Model
    if avg_train_loss < best_test_loss:
        best_test_loss = avg_train_loss
        save_path = os.path.join("saved_models", "best_model.pth")
        torch.save(model.state_dict(), save_path)
        print(f"--> Best model saved at epoch {epoch} with loss {avg_test_loss:.4f}")

    scheduler.step()


#Plotting
plot_metrics_x_epochs(x_value_train, train_loss_list, "Train loss")
plot_metrics_x_epochs(x_value_test, test_loss_list, "Test loss")

print("Training Complete!")