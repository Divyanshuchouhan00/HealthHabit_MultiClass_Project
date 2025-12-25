import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from train import X_test, y_test
from model.health_model import HealthNet

device = "cuda" if torch.cuda.is_available() else "cpu"

model = HealthNet().to(device)
model.load_state_dict(torch.load("health_model.pth"))
model.eval()

X_test = torch.tensor(X_test, dtype=torch.float32).to(device)

with torch.no_grad():
    outputs = model(X_test)
    preds = torch.argmax(outputs, dim=1).cpu().numpy()

print("Accuracy :", accuracy_score(y_test, preds))
print("Precision:", precision_score(y_test, preds, average="weighted"))
print("Recall   :", recall_score(y_test, preds, average="weighted"))
print("F1 Score :", f1_score(y_test, preds, average="weighted"))
