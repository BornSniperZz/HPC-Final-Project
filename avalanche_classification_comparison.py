import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import torch.nn as nn
import torch
import random
import time

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

class AvalancheNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),           # randomly zeros 30% of neurons, prevents overfitting
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.network(x)

def load_data():
    avalanche_data = pd.read_csv('Switzerland Datasets/data_rf2_tidy.csv', low_memory=False)
    # Drop columns that aren't useful as features
    drop_cols = [
        'Unnamed: 0',  # row index
        'datum',  # date string
        'station_code',  # identifier
        'sector_id',  # identifier
        'warnreg',  # identifier
        'set',  # train/test label from original study, not a feature
        'elevation_th'  # categorical threshold, not a measurement
    ]

    avalanche_clean = avalanche_data.drop(columns=drop_cols)

    # Drop rows where target is missing
    avalanche_clean = avalanche_clean.dropna(subset=['dangerLevel'])

    # Separate X and y
    y = avalanche_clean['dangerLevel'].astype(int) - 1  # converts 1-5 → 0-4
    X = avalanche_clean.drop(columns=['dangerLevel'])

    # Drop any remaining columns with too many nulls (>20%)
    X = X.dropna(thresh=int(0.8 * len(X)), axis=1)

    # Fill remaining nulls with column median
    X = X.fillna(X.median())

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train random forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    importances = pd.Series(rf.feature_importances_, index=X.columns)
    top20 = importances.nlargest(20).sort_values()
    useful_attributes = list(top20.keys())

    # 1. Select the most important features
    X_train = X_train[useful_attributes]
    X_test = X_test[useful_attributes]

    # 2. Convert to tensors
    X_train_t = torch.tensor(X_train.values, dtype=torch.float32)
    X_test_t = torch.tensor(X_test.values, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values, dtype=torch.long)
    y_test_t = torch.tensor(y_test.values, dtype=torch.long)

    # 3. Wrap in datasets
    train_dataset = TensorDataset(X_train_t, y_train_t)
    test_dataset = TensorDataset(X_test_t, y_test_t)

    # 4. Create loaders
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)

    return train_loader, test_loader

def train_model_and_evaluate(device, train_loader, test_loader, epochs):
    # --- Setup ---
    print(f"Training on: {device}")

    input_size  = train_loader.dataset.tensors[0].shape[1]  # number of features selected (e.g. 20)
    hidden_size = 64  # neurons per hidden layer
    output_size = 5   # danger levels 1-5

    model = AvalancheNet(input_size, hidden_size, output_size).to(device)

    class_counts = torch.tensor([1751, 1888, 1952, 248, 21], dtype=torch.float)

    class_weights = 1.0 / torch.sqrt(class_counts)  # softer than inverse freq
    class_weights = class_weights / class_weights.sum()

    class_weights = class_weights.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    losses = []
    start = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for X_batch, y_batch in train_loader:
            # Move data to same device as model (CPU or GPU)
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        losses.append(total_loss / len(train_loader))
        scheduler.step(total_loss / len(train_loader))

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs} | Loss: {total_loss / len(train_loader):.4f}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_time = time.time() - start
    print(f"\nTraining time on {device}: {elapsed_time:.2f}s")

    throughput =  len(train_loader.dataset) * epochs / elapsed_time
    print(f"Throughput: {throughput:.0f} samples/sec")

    all_preds = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    # Full breakdown
    print(classification_report(all_labels, all_preds, zero_division=0))

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main(device_str):
    # Set the seeds for reproducibility
    set_seed()

    # Load the avalanche dataset, extract the useful features, set up the train/test split
    train_loader, test_loader = load_data()

    # Train the model and evaluate it
    epochs = 100
    device = torch.device(device_str)
    train_model_and_evaluate(device, train_loader, test_loader, epochs)

if __name__ == "__main__":
    # "cpu" or "cuda"
    main("cpu")