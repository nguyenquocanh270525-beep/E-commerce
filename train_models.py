import pickle
import numpy as np
from collections import Counter
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 0. NẠP DỮ LIỆU ĐÃ TIỀN XỬ LÝ
# ==========================================
print("1. Đang nạp dữ liệu từ diginetica_processed.pkl...")
with open('diginetica_processed.pkl', 'rb') as f:
    data = pickle.load(f)

train_seqs = data['train_seqs']
train_labels = data['train_labels']
test_seqs = data['test_seqs']
test_labels = data['test_labels']
num_items = data['num_items']

print(f"-> Tổng số Item độc lập (kể cả padding 0): {num_items}")
print(f"-> Số mẫu Train: {len(train_seqs)} | Số mẫu Test: {len(test_seqs)}")

# ==========================================
# 1. PHƯƠNG PHÁP CƠ BẢN (BASELINE): POPULARITY
# ==========================================
print("\n--------------------------------------------------")
print("Đang đánh giá Phương pháp Cơ bản: POPULARITY MODEL...")
pop_counts = Counter(train_labels)
top_20_pop = [item for item, _ in pop_counts.most_common(20)]

pop_hits, pop_mrrs = [], []
for label in tqdm(test_labels, desc="Evaluating Popularity"):
    if label in top_20_pop:
        pop_hits.append(1)
        rank = top_20_pop.index(label) + 1
        pop_mrrs.append(1.0 / rank)
    else:
        pop_hits.append(0)
        pop_mrrs.append(0.0)

pop_recall = np.mean(pop_hits)
pop_mrr = np.mean(pop_mrrs)
print(f"Kết quả Popularity Model -> Recall@20: {pop_recall:.4f} | MRR@20: {pop_mrr:.4f}")

# ==========================================
# 2. CHUẨN BỊ DATASET & DATALOADER CHUNG
# ==========================================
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
        return (
            torch.tensor(padded_seq, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long)
        )

batch_size = 512
train_dataset = SeqDataset(train_seqs, train_labels, max_len=20)
test_dataset = SeqDataset(test_seqs, test_labels, max_len=20)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nĐang sử dụng thiết bị huấn luyện: {device}")

criterion = nn.CrossEntropyLoss()
epochs = 3

def evaluate_model(eval_fn, loader, desc_text):
    hits, mrrs = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc_text):
            outputs, labels_np = eval_fn(batch)
            _, top_k = outputs.topk(20, dim=1)
            top_k_np = top_k.cpu().numpy()

            # Tính vector hóa nhanh hơn vòng lặp từng phần tử
            matches = (top_k_np == labels_np[:, None])
            hit_mask = matches.any(axis=1)
            hits.extend(hit_mask.astype(np.float32))

            ranks = np.argmax(matches, axis=1) + 1
            batch_mrr = np.where(hit_mask, 1.0 / ranks, 0.0)
            mrrs.extend(batch_mrr)

    return float(np.mean(hits)), float(np.mean(mrrs))

# ==========================================
# 3. PHƯƠNG PHÁP TIÊN TIẾN 1: GRU4REC (RNN)
# ==========================================
print("\n--------------------------------------------------")
print("Đang chuẩn bị mô hình Tiên tiến 1: GRU4Rec (PyTorch)...")

class GRU4Rec(nn.Module):
    def __init__(self, num_items, emb_dim=64, hidden_dim=128):
        super(GRU4Rec, self).__init__()
        self.emb = nn.Embedding(num_items, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_items)

    def forward(self, x):
        x = self.emb(x)
        _, hidden = self.gru(x)
        logits = self.fc(hidden[-1])
        return logits

model_gru = GRU4Rec(num_items, emb_dim=64, hidden_dim=128).to(device)
optimizer_gru = torch.optim.Adam(model_gru.parameters(), lr=0.001)

print(f"Bắt đầu huấn luyện GRU4Rec ({epochs} epochs)...")
for epoch in range(epochs):
    model_gru.train()
    total_loss = 0.0
    progress_bar = tqdm(train_loader, desc=f"GRU4Rec Epoch {epoch+1}/{epochs}")
    for seqs, labels in progress_bar:
        seqs, labels = seqs.to(device), labels.to(device)
        optimizer_gru.zero_grad()
        outputs = model_gru(seqs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_gru.step()

        total_loss += loss.item()
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    print(f"-> Hoàn tất Epoch {epoch+1}/{epochs} | Loss trung bình: {total_loss/len(train_loader):.4f}")

model_gru.eval()
def eval_gru(batch):
    seqs, labels = batch
    seqs = seqs.to(device)
    logits = model_gru(seqs)
    return logits, labels.numpy()

gru_recall, gru_mrr = evaluate_model(eval_gru, test_loader, "Evaluating GRU4Rec")

# ==========================================
# 4. PHƯƠNG PHÁP TIÊN TIẾN 2: SR-GNN (GRAPH NEURAL NETWORK)
# ==========================================
print("\n--------------------------------------------------")
print("Đang chuẩn bị mô hình Tiên tiến 2: SR-GNN (PyTorch)...")

class GNNLayer(nn.Module):
    def __init__(self, hidden_size):
        super(GNNLayer, self).__init__()
        self.hidden_size = hidden_size
        self.w_in = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_out = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gru = nn.GRUCell(hidden_size, hidden_size)
        self.linear_transform = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, A, hidden):
        # A: [Batch, Seq_Len, 2 * Seq_Len]
        # hidden: [Batch, Seq_Len, Hidden_Size]
        max_len = hidden.size(1)
        input_in = self.w_in(hidden)
        input_out = self.w_out(hidden)

        a_in = torch.matmul(A[:, :, :max_len], input_in)
        a_out = torch.matmul(A[:, :, max_len:], input_out)
        a = torch.cat([a_in, a_out], dim=-1)

        batch_size = hidden.size(0)
        a_flat = self.linear_transform(a.reshape(-1, 2 * self.hidden_size))
        h_flat = hidden.reshape(-1, self.hidden_size)

        h_new = self.gru(a_flat, h_flat)
        return h_new.reshape(batch_size, max_len, self.hidden_size)

class SRGNN(nn.Module):
    def __init__(self, num_items, emb_dim=64, hidden_dim=64):
        super(SRGNN, self).__init__()
        self.embedding = nn.Embedding(num_items, emb_dim, padding_idx=0)
        self.gnn = GNNLayer(hidden_dim)

        self.w_1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.q = nn.Linear(hidden_dim, 1, bias=False)
        self.w_c = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_items)

    def forward(self, inputs, A):
        hidden = self.embedding(inputs)
        hidden = self.gnn(A, hidden)

        ht = hidden[:, -1, :]               # Local preference (bước cuối)
        q1 = self.w_1(ht).unsqueeze(1)      # [Batch, 1, Hidden_Dim]
        q2 = self.w_2(hidden)               # [Batch, Seq_Len, Hidden_Dim]
        alpha = self.q(torch.sigmoid(q1 + q2))

        sg = torch.sum(alpha * hidden, dim=1)  # Global preference
        sh = self.w_c(torch.cat([sg, ht], dim=-1))
        logits = self.fc(sh)
        return logits

def sr_gnn_collate_fn(batch):
    seqs, labels = zip(*batch)
    seqs = torch.stack(seqs)
    labels = torch.stack(labels)

    batch_size, max_len = seqs.size()
    A = torch.zeros((batch_size, max_len, 2 * max_len), dtype=torch.float)

    seqs_np = seqs.numpy()
    for i in range(batch_size):
        for j in range(max_len - 1):
            u, v = j, j + 1
            if seqs_np[i, u] != 0 and seqs_np[i, v] != 0:
                A[i, u, v] = 1.0
                A[i, v, max_len + u] = 1.0

    sum_A = A.sum(dim=-1, keepdim=True)
    sum_A[sum_A == 0] = 1.0
    A = A / sum_A
    return seqs, A, labels

srgnn_train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True, collate_fn=sr_gnn_collate_fn
)
srgnn_test_loader = DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False, collate_fn=sr_gnn_collate_fn
)

model_srgnn = SRGNN(num_items, emb_dim=64, hidden_dim=64).to(device)
optimizer_srgnn = torch.optim.Adam(model_srgnn.parameters(), lr=0.001)

print(f"Bắt đầu huấn luyện SR-GNN ({epochs} epochs)...")
for epoch in range(epochs):
    model_srgnn.train()
    total_loss = 0.0
    progress_bar = tqdm(srgnn_train_loader, desc=f"SR-GNN Epoch {epoch+1}/{epochs}")
    for seqs, A, labels in progress_bar:
        seqs, A, labels = seqs.to(device), A.to(device), labels.to(device)
        optimizer_srgnn.zero_grad()
        outputs = model_srgnn(seqs, A)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_srgnn.step()

        total_loss += loss.item()
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    print(f"-> Hoàn tất Epoch {epoch+1}/{epochs} | Loss trung bình: {total_loss/len(srgnn_train_loader):.4f}")

model_srgnn.eval()
def eval_srgnn(batch):
    seqs, A, labels = batch
    seqs, A = seqs.to(device), A.to(device)
    logits = model_srgnn(seqs, A)
    return logits, labels.numpy()

gnn_recall, gnn_mrr = evaluate_model(eval_srgnn, srgnn_test_loader, "Evaluating SR-GNN")

# ==========================================
# 5. TỔNG HỢP KẾT QUẢ SO SÁNH 3 MÔ HÌNH
# ==========================================
print("\n==================================================")
print("          BẢNG TỔNG HỢP KẾT QUẢ SO SÁNH          ")
print("==================================================")
print(f"{'Mô hình':<25} | {'Recall@20':<10} | {'MRR@20':<10}")
print("-" * 53)
print(f"{'Popularity (Baseline)':<25} | {pop_recall:<10.4f} | {pop_mrr:<10.4f}")
print(f"{'GRU4Rec (Advanced RNN)':<25} | {gru_recall:<10.4f} | {gru_mrr:<10.4f}")
print(f"{'SR-GNN (Advanced GNN)':<25} | {gnn_recall:<10.4f} | {gnn_mrr:<10.4f}")
print("==================================================")