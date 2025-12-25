import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data.dataset import HealthDataset
from model.health_model import HealthNet

# ----------------- Data Creation -----------------
np.random.seed(42)
samples = 1000

data = {
    "age": np.random.randint(18, 60, samples),
    "bmi": np.random.uniform(18, 35, samples),
    "steps": np.random.randint(1000, 15000, samples),
    "sleep": np.random.uniform(4, 9, samples),
    "junk": np.random.randint(0, 7, samples),
    "exercise": np.random.randint(0, 120, samples),
}

df = pd.DataFrame(data)

df["label"] = np.where(df["steps"] < 4000, 0,
                np.where(df["steps"] < 9000, 1, 2))

X = df.drop("label", axis=1).values
y = df["label"].values

# ----------------- Split -----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ----------------- Scaling -----------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------------- Dataset -----------------
train_ds = HealthDataset(X_train, y_train)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)

# ----------------- Model -----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = HealthNet().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ----------------- Training -----------------
epochs = 30
for epoch in range(epochs):
    model.train()
    loss_sum = 0

    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)

        loss.backward()
        optimizer.step()

        loss_sum += loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss_sum:.4f}")

torch.save(model.state_dict(), "health_model.pth")
print("Model saved!")
