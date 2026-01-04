import pandas as pd
import numpy as np

# 读取数据，将 '-' 视为 NaN
df = pd.read_csv("data/29369987/cu_cr_x_data.csv", na_values=['-'])

# 定义列组（方便分析）
meta_cols = ['doi', 'title', 'authors', 'journal', 'year', 'fig_num', 'figure_caption', 'curve_num', 'curve_color', 'legend_name', 'materials_unit', 'source_reliability', 'flag_note']
# 元素列 (从Cu到Zr)
element_cols = ['Cu', 'Ag', 'Al', 'B', 'Ce', 'Co', 'Cr', 'Er', 'Fe', 'Hf', 'Mg', 'Mn', 'Nb', 'Ni', 'Sc', 'Si', 'Sn', 'Ti', 'Y', 'Zn', 'Zr']
# 目标列
target_cols = ['y_data', 'y_name', 'y_unit']
# 剩余的视为工艺参数
process_cols = [c for c in df.columns if c not in meta_cols + element_cols + target_cols]

def analyze_columns(df, cols, group_name):
    print(f"--- 分析组: {group_name} ---")
    print(f"{'Column Name':<30} | {'Type':<10} | {'Missing %':<10} | {'Unique Val':<10} | {'Example'}")
    print("-" * 90)
    for col in cols:
        if col not in df.columns: continue
        
        # 转换类型尝试（有些数字可能被读成object）
        try:
            numeric_series = pd.to_numeric(df[col], errors='coerce')
            is_numeric = numeric_series.notna().sum() > 0
            if is_numeric:
                dtype = "Numeric"
                unique_cnt = numeric_series.nunique()
                example = numeric_series.dropna().iloc[0] if not numeric_series.dropna().empty else "All NaNs"
            else:
                dtype = "Object"
                unique_cnt = df[col].astype(str).nunique()
                example = df[col].dropna().iloc[0] if not df[col].dropna().empty else "All NaNs"
        except:
            dtype = "Object"
            unique_cnt = df[col].astype(str).nunique()
            example = str(df[col].iloc[0])[:20]

        missing_pct = round(df[col].isna().mean() * 100, 1)
        
        print(f"{col:<30} | {dtype:<10} | {missing_pct:<10} | {unique_cnt:<10} | {example}")
    print("\n")

# 执行分析
analyze_columns(df, target_cols, "目标变量 (Targets)")
analyze_columns(df, element_cols, "合金成分 (Composition)")
analyze_columns(df, process_cols, "工艺参数 (Processing)")
analyze_columns(df, ['alloy classification', 'process classification'], "分类特征 (Classifications)")

# 检查 y_name 有多少种（决定是单任务还是多任务）
print("--- 目标变量类型分布 (y_name) ---")
print(df['y_name'].value_counts())