import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ----- 参数设置 -----
data_dir = 'posdata'  # Excel文件夹
window_size = 30       # 时间窗口长度t
batch_size = 64
epochs = 30
lr = 0.001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----- 自定义数据集类 -----
class GripDataset(Dataset):
    def __init__(self, data_dir, window_size):
        self.samples = []
        self.labels = []
        self.scaler = StandardScaler()

        for label, file in enumerate(sorted(os.listdir(data_dir))):
            if file.endswith('.xlsx'):
                df = pd.read_excel(os.path.join(data_dir, file))
                values = df.iloc[:, 1:6].values  # 忽略时间戳
                values = self.scaler.fit_transform(values)  # 归一化
                for i in range(0, len(values) - window_size + 1, window_size):
                    window = values[i:i+window_size]
                    self.samples.append(window)
                    self.labels.append(label)

        self.samples = torch.tensor(self.samples, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]

# ----- 定义 CNN 模型 -----
class GripCNN(nn.Module):
    def __init__(self, input_channels=1, num_classes=8):
        super(GripCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=(3, 3), padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(16, 32, kernel_size=(3, 3), padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 1))
        )
        self.flatten_dim = (window_size // 4) * 5 * 32
        self.fc = nn.Sequential(
            nn.Linear(self.flatten_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(1)  # 添加通道维度： [B, 1, t, 5]
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ----- 加载数据 -----
dataset = GripDataset(data_dir, window_size)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=batch_size)

# ----- 模型训练 -----
model = GripCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

def evaluate(loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            _, preds = torch.max(outputs, 1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total

train_acc_list, val_acc_list = [], []

for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

    train_acc = evaluate(train_loader)
    val_acc = evaluate(val_loader)
    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)
    print(f"Epoch {epoch+1}/{epochs} - Train Acc: {train_acc:.4f} - Val Acc: {val_acc:.4f}")

# ----- 保存模型 -----
torch.save(model.state_dict(), "grip_cnn_model.pth")

# ----- 可视化 -----
plt.plot(train_acc_list, label='Train Acc')
plt.plot(val_acc_list, label='Val Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training Curve')
plt.show()
