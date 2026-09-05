import pickle
import numpy as np
from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

print("1. Đang nạp dữ liệu từ diginetica_processed.pkl...")
with open('diginetica_processed.pkl', 'rb') as f:
    data = pickle.load(f)

train_seqs = data['train_seqs']
train_labels = data['train_labels']
test_seqs = data['test_seqs']
test_labels = data['test_labels']
num_items = data['num_items']

print(f"-> Tổng số Item độc lập: {num_items}")

# ==========================================
# 1. PHƯƠNG PHÁP CƠ BẢN (BASELINE): POPULARITY
# ==========================================
print("\n--------------------------------------------------")
print("Đang đánh giá Phương pháp Cơ bản: POPULARITY MODEL...")
pop_counts = Counter(train_labels)
top_20_pop = [item for item, _ in pop_counts.most_common(20)]

pop_hits, pop_mrrs = [], []
for label in test_labels:
    if label in top_20_pop:
        pop_hits.append(1)
        rank = top_20_pop.index(label) + 1
        pop_mrrs.append(1.0 / rank)
    else:
        pop_hits.append(0)
        pop_mrrs.append(0.0)

pop_recall = np.mean(pop_hits)
pop_mrr = np.mean(pop_mrrs)
print(f" Kết quả Popularity Model:")
print(f"   - Recall@20: {pop_recall:.4f}")
print(f"   - MRR@20   : {pop_mrr:.4f}")

# ==========================================
# 2. PHƯƠNG PHÁP TIÊN TIẾN: GRU4REC (DEEP LEARNING)
# ==========================================
print("\n--------------------------------------------------")
print("Đang chuẩn bị mô hình Tiên tiến: GRU4Rec (PyTorch)...")

class SeqDataset(Dataset):
    def __init__(self, seqs, labels, max_len=20):
        self.seqs = seqs
        self.labels = labels
        self.max_len = max_len

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx][-self.max_len:]
        pad_len = self.max_len - len(seq)
        padded_seq = [0] * pad_len + seq
        return torch.tensor(padded_seq, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)

train_dataset = SeqDataset(train_seqs, train_labels)
train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)

class GRU4Rec(nn.Module):
    def __init__(self, num_items, emb_dim=64, hidden_dim=128):
        super(GRU4Rec, self).__init__()
        self.emb = nn.Embedding(num_items, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_items)

    def forward(self, x):
        x = self.emb(x)
        out, hidden = self.gru(x)
        logits = self.fc(hidden[-1])
        return logits

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Đang sử dụng thiết bị huấn luyện: {device}")

model = GRU4Rec(num_items).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Huấn luyện 3 Epochs
epochs = 3
print(f"\nBắt đầu huấn luyện GRU4Rec ({epochs} epochs)...")
model.train()
for epoch in range(epochs):
    total_loss = 0
    for step, (seqs, labels) in enumerate(train_loader):
        seqs, labels = seqs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(seqs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
        if (step + 1) % 500 == 0:
            print(f"   Epoch {epoch+1}/{epochs} | Step {step+1}/{len(train_loader)} | Loss: {loss.item():.4f}")
            
    print(f" Epoch {epoch+1}/{epochs} Hoàn tất! Loss trung bình: {total_loss/len(train_loader):.4f}")

# Đánh giá trên tập Test
print("\nĐang đánh giá GRU4Rec trên tập Test...")
test_dataset = SeqDataset(test_seqs, test_labels)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

model.eval()
gru_hits, gru_mrrs = [], []
with torch.no_grad():
    for seqs, labels in test_loader:
        seqs = seqs.to(device)
        outputs = model(seqs)
        _, top_k = outputs.topk(20, dim=1)
        top_k = top_k.cpu().numpy()
        labels = labels.numpy()

        for i in range(len(labels)):
            if labels[i] in top_k[i]:
                gru_hits.append(1)
                rank = np.where(top_k[i] == labels[i])[0][0] + 1
                gru_mrrs.append(1.0 / rank)
            else:
                gru_hits.append(0)
                gru_mrrs.append(0.0)

gru_recall = np.mean(gru_hits)
gru_mrr = np.mean(gru_mrrs)

# ==========================================
# 3. TỔNG HỢP KẾT QUẢ SO SÁNH
# ==========================================
print("\n==================================================")
print("              BẢNG TỔNG HỢP KẾT QUẢ               ")
print("==================================================")
print(f"{'Mô hình':<20} | {'Recall@20':<10} | {'MRR@20':<10}")
print("-" * 48)
print(f"{'Popularity (Baseline)':<20} | {pop_recall:<10.4f} | {pop_mrr:<10.4f}")
print(f"{'GRU4Rec (Advanced)':<20} | {gru_recall:<10.4f} | {gru_mrr:<10.4f}")
print("==================================================")