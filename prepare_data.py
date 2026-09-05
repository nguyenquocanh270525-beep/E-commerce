import pandas as pd
import pickle

print("1. Đang đọc dữ liệu train-item-views.csv...")
df = pd.read_csv('train-item-views.csv', sep=';')

# Giữ các cột cần thiết cho mô hình
df = df[['sessionId', 'itemId', 'timeframe', 'eventdate']]

print("2. Lọc nhiễu (item xuất hiện quá ít & session quá ngắn)...")
# Lọc item xuất hiện < 5 lần
item_counts = df['itemId'].value_counts()
df = df[df['itemId'].isin(item_counts[item_counts >= 5].index)]

# Lọc session có < 2 lượt xem (không đủ chuỗi để dự đoán item tiếp theo)
session_counts = df['sessionId'].value_counts()
df = df[df['sessionId'].isin(session_counts[session_counts >= 2].index)]

print("3. Sắp xếp thứ tự hành vi theo thời gian...")
df['eventdate'] = pd.to_datetime(df['eventdate'])
df = df.sort_values(by=['sessionId', 'eventdate', 'timeframe'])

print("4. Phân chia tập Train và Test theo thời gian (7 ngày cuối làm Test)...")
max_date = df['eventdate'].max()
split_date = max_date - pd.Timedelta(days=7)

train_df = df[df['eventdate'] < split_date]
test_df = df[df['eventdate'] >= split_date]

# Chỉ giữ lại các item ở Test nếu đã từng xuất hiện trong tập Train
train_items = set(train_df['itemId'].unique())
test_df = test_df[test_df['itemId'].isin(train_items)]

# Map ID sản phẩm về chuỗi số nguyên từ 1 đến N (để đưa vào Embedding layer)
item_to_id = {item: i + 1 for i, item in enumerate(train_items)}

def create_sequences(data_df):
    seqs, labels = [], []
    grouped = data_df.groupby('sessionId')['itemId'].apply(list)
    for session in grouped:
        mapped = [item_to_id[item] for item in session if item in item_to_id]
        if len(mapped) < 2:
            continue
        # Sinh chuỗi Input (X) và Target Label (y)
        for i in range(1, len(mapped)):
            seqs.append(mapped[:i])
            labels.append(mapped[i])
    return seqs, labels

train_seqs, train_labels = create_sequences(train_df)
test_seqs, test_labels = create_sequences(test_df)

data_dict = {
    'train_seqs': train_seqs,
    'train_labels': train_labels,
    'test_seqs': test_seqs,
    'test_labels': test_labels,
    'num_items': len(item_to_id) + 1
}

# Lưu kết quả ra file pickle
with open('diginetica_processed.pkl', 'wb') as f:
    pickle.dump(data_dict, f)

print(f"✅ Đã tạo xong dữ liệu! File 'diginetica_processed.pkl' sẵn sàng.")
print(f"Số mẫu Train: {len(train_seqs)} | Số mẫu Test: {len(test_seqs)}")