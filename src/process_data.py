import pandas as pd
import numpy as np
import torch
from torch_frame import stype
from torch_frame.data import Dataset
from torch_frame.data import DataLoader

# ==========================================
# 1. 原始数据清洗 (Data Cleaning)
# ==========================================
def load_and_clean_data(csv_path=None, raw_df=None):
    """
    加载并清洗数据，处理成符合 PyTorch Frame 要求的格式
    """
    if raw_df is None and csv_path:
        # 假设读取文件
        df = pd.read_csv(csv_path, na_values=['-', ' -', '- '])
    else:
        df = raw_df.copy()

    # A. 筛选有效任务
    valid_tasks = ['hardness', 'conductivity', 'UTS']
    df = df[df['y_name'].isin(valid_tasks)].copy()
    
    # B. 清洗带符号的数值列 (去除 '%')
    for col in ['CR1', 'CR2', 'CR3']:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.replace('%', '', regex=False)
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # C. 物理意义填充 (关键步骤！)
    # PyTorch Frame 有自动填充，但在材料学中，成分缺失 = 0，不能用均值填充
    element_cols = ['Cu', 'Ag', 'Al', 'B', 'Ce', 'Co', 'Cr', 'Er', 'Fe', 'Hf', 
                    'Mg', 'Mn', 'Nb', 'Ni', 'Sc', 'Si', 'Sn', 'Ti', 'Y', 'Zn', 'Zr']
    # 工艺参数缺失通常也意味着该步骤未执行，填0
    process_num_cols = ['homogenization temperature (℃)', 'homogenization time (h)', 
                        'hot rolling or forging', 'solution temperature (℃)', 'solution time (h)',
                        'CR1', 'Temp1 (℃)', 'time1 (h)', 
                        'CR2', 'Temp2 (℃)', 'time2 (h)', 
                        'CR3', 'Temp3 (℃)', 'time3 (h)']
    
    # 将这些列的 NaN 填补为 0.0
    cols_to_fill_zero = element_cols + process_num_cols
    # 确保这些列存在于df中
    existing_cols = [c for c in cols_to_fill_zero if c in df.columns]
    df[existing_cols] = df[existing_cols].fillna(0.0)
    
    return df

# ==========================================
# 2. 定义语义类型 (Semantic Types)
# ==========================================
def get_stype_config(df):
    """
    告诉 PyTorch Frame 每一列是什么类型
    修正版：必须包含目标列 y_data
    """
    col_to_stype = {}
    
    # 1. 需要排除的列 (ID、无关元数据等)
    # 注意：y_data 不能在这里排除！y_name 也不排除（作为特征）
    exclude_cols = ['doi', 'title', 'authors', 'journal', 'year', 'fig_num', 
                    'figure_caption', 'curve_num', 'curve_color', 'legend_name', 
                    'materials_unit', 'source_reliability', 'flag_note', 
                    'y_unit'] # y_unit 排除，但 y_data 和 y_name 保留
    
    # 2. 自动识别数值型
    for col in df.columns:
        if col in exclude_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            col_to_stype[col] = stype.numerical
    
    # 3. 显式指定类别型 (Categorical)
    # y_name 作为输入特征，告诉模型现在预测什么任务
    cat_cols = ['alloy classification', 'process classification', 'y_name']
    for col in cat_cols:
        if col in df.columns:
            col_to_stype[col] = stype.categorical
            
    # 4. [关键修复] 显式指定目标列类型
    if 'y_data' in df.columns:
        col_to_stype['y_data'] = stype.numerical
            
    return col_to_stype

# ==========================================
# 3. 执行流程
# ==========================================

# 假设 df 已经在内存中 (使用你之前读取的数据)
# 如果你需要读取文件: df_raw = pd.read_csv("your_data.csv")
# 这里我们直接使用之前的 df 变量 (请确保你的环境中已有 df)
# 为了演示，我先模拟调用清洗函数
# df_clean = load_and_clean_data(raw_df=df) # <--- 请使用这一行

# -------------------------------------------------
# 这里的代码块是为了让你直接复制运行，假设 df 是上一轮对话的数据
# 你需要先确保 df 存在。如果没有，请告诉我，我提供完整模拟数据生成代码。
# -------------------------------------------------
df = pd.read_csv("data/29369987/cu_cr_x_data.csv", na_values=['-'])

# 1. 清洗数据
df_clean = load_and_clean_data(raw_df=df)
# ==========================================
# 修复：处理条件依赖的稀疏列
# ==========================================

# 1. 定义那些“有时有、有时没有”的列
conditional_cols = [
    'homogenization temperature (℃)', 'homogenization time (h)', 
    'hot rolling or forging', 
    'Temp1 (℃)', 'time1 (h)', 
    'Temp2 (℃)', 'time2 (h)', 
    'CR2',          # 有时候冷轧也有多步
    'Temp3 (℃)', 'time3 (h)',
    'CR3'
]

# 2. 强制转为数值 (Force Numeric)
# errors='coerce' 会把无法转数字的字符（如 '-', 'None'）变成 NaN
for col in conditional_cols:
    if col in df_clean.columns:
        # 这一步非常关键！它把 "Object" 变成了 "Float"
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
        # 3. 填充 NaN 为 0.0
        # 告诉模型：如果是NaN，意味着该步骤温度为0，时间为0
        df_clean[col] = df_clean[col].fillna(0.0)

print("修复完成！现在的列类型检查：")
print(df_clean[conditional_cols].dtypes)

# 2. 定义列类型映射
col_to_stype = get_stype_config(df_clean)

print("识别到的列类型配置:")
for col, t in col_to_stype.items():
    print(f"{col}: {t}")

# 3. 创建 PyTorch Frame Dataset
# target_col 指定我们要预测的那一列
dataset = Dataset(df=df_clean, 
                  col_to_stype=col_to_stype, 
                  target_col='y_data')

# 4. 物化 (Materialization)
# 这一步会将 Pandas 数据转换为 TensorFrame，并计算统计信息（均值、方差、类别字典等）
dataset.materialize()

print(f"\n数据集构建完成！\n样本数: {len(dataset)}")
print(f"特征张量形状: {dataset.tensor_frame.feat_dict[stype.numerical].shape}")

# ==========================================
# 4. 数据集切分 (按论文 DOI 切分) - 高级技巧
# ==========================================
# 这是一个防止数据泄露的关键步骤。我们不能随机切分，必须按文章切分。

# 获取所有唯一的 DOI
dois = df_clean['doi'].unique()
np.random.seed(42)
np.random.shuffle(dois)

# 80% 训练, 10% 验证, 10% 测试
n_train = int(len(dois) * 0.8)
n_val = int(len(dois) * 0.1)

train_dois = dois[:n_train]
val_dois = dois[n_train:n_train+n_val]
test_dois = dois[n_train+n_val:]

# 创建掩码 (Mask)
train_mask = df_clean['doi'].isin(train_dois).values
val_mask = df_clean['doi'].isin(val_dois).values
test_mask = df_clean['doi'].isin(test_dois).values

# 使用掩码切分 Dataset
train_dataset = dataset[train_mask]
val_dataset = dataset[val_mask]
test_dataset = dataset[test_mask]

print(f"训练集: {len(train_dataset)} | 验证集: {len(val_dataset)} | 测试集: {len(test_dataset)}")

# ==========================================
# 5. 创建 DataLoader
# ==========================================
train_loader = DataLoader(train_dataset.tensor_frame, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset.tensor_frame, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset.tensor_frame, batch_size=32, shuffle=False)

# 测试从 Loader 中取一个 Batch
batch = next(iter(train_loader))
print("\nBatch 数据概览:")
print(batch)
print(f"数值特征 Batch 形状: {batch.feat_dict[stype.numerical].shape}")
print(f"类别特征 Batch 形状: {batch.feat_dict[stype.categorical].shape}")
print(f"目标值 y 形状: {batch.y.shape}")

import torch
import torch.nn.functional as F
from torch_frame.nn import FTTransformer
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import math

# 1. 设置计算设备 (优先使用 GPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Training on: {device}")

# 2. 实例化 FT-Transformer 模型
# 这是一个 SOTA 表格模型，能同时处理 Embedding 和 数值特征
model = FTTransformer(
    channels=128,          # 隐藏层维度，数据量约3000，128足够
    out_channels=1,        # 回归任务输出 1 个值
    num_layers=4,          # Transformer 层数，3-4层比较适中
    num_heads=8,           # 多头注意力头数
    col_stats=dataset.col_stats,  # 传入刚才计算的统计信息
    col_names_dict=dataset.tensor_frame.col_names_dict,
).to(device)

# 3. 定义优化器和损失函数
# 学习率设为 1e-3 是 Transformer 的典型设置
optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = CosineAnnealingLR(optimizer, T_max=200) # 余弦退火，让后期收敛更稳

# 4. 定义训练函数
def train():
    model.train()
    loss_sum = 0
    total_samples = 0
    
    for tf in train_loader:
        tf = tf.to(device)
        
        # 前向传播
        pred = model(tf)
        
        # 计算损失 (MSE)
        # view(-1) 是为了确保维度对齐 [batch_size]
        loss = F.mse_loss(pred.view(-1), tf.y.view(-1))
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        loss_sum += float(loss) * len(tf.y)
        total_samples += len(tf.y)
        
    scheduler.step()
    return loss_sum / total_samples

# 5. 定义评估函数 (计算 RMSE 和 MAE)
@torch.no_grad()
def test(loader):
    model.eval()
    mse_sum = 0
    mae_sum = 0
    total_samples = 0
    
    for tf in loader:
        tf = tf.to(device)
        pred = model(tf).view(-1)
        target = tf.y.view(-1)
        
        mse_sum += float(F.mse_loss(pred, target, reduction='sum'))
        mae_sum += float(F.l1_loss(pred, target, reduction='sum'))
        total_samples += len(target)
        
    rmse = math.sqrt(mse_sum / total_samples)
    mae = mae_sum / total_samples
    return rmse, mae

# ==========================================
# 6. 主训练循环
# ==========================================
print("\n🔥 Start Training...")
best_val_rmse = float('inf')
patience = 20  # 早停机制：如果20轮没提升就停止
no_improve_count = 0

epochs = 200 # 总轮数
for epoch in range(1, epochs + 1):
    train_loss = train()
    val_rmse, val_mae = test(val_loader)
    
    # 打印进度 (每10轮)
    if epoch % 10 == 0 or epoch == 1:
        print(f'Epoch: {epoch:03d} | Train Loss: {train_loss:.4f} | '
              f'Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f}')
    
    # 保存最佳模型
    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        no_improve_count = 0
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        no_improve_count += 1
        
    # 早停
    if no_improve_count >= patience:
        print(f"\n⏹ Early stopping at epoch {epoch}!")
        break

# ==========================================
# 7. 最终测试
# ==========================================
print("\n✅ Training Finished. Loading best model...")
model.load_state_dict(torch.load('best_model.pth'))

train_rmse, train_mae = test(train_loader)
test_rmse, test_mae = test(test_loader)

print("-" * 50)
print(f"Final Results (Best Model):")
print(f"Train Set -> RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}")
print(f"Test  Set -> RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}")
print("-" * 50)