import os
import sys
import pandas as pd

# 自動鎖定當前腳本所在的 archive 資料夾路徑
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSTINGS_FILE = os.path.join(BASE_DIR, "linkedin_job_postings.csv")
SKILLS_FILE = os.path.join(BASE_DIR, "job_skills.csv")
SUMMARY_FILE = os.path.join(BASE_DIR, "job_summary.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step2_1_report.txt")

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)
pd.set_option('display.width', 1000)

# 建立同步輸出機制（同時印在終端機並寫入 txt 檔，避免終端機截斷）
class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger(REPORT_FILE)

def profile_dataframe(df, table_name):
    print(f"\n{'='*65}")
    print(f"【資料表剖析】: {table_name}")
    print(f"總列數 (Rows): {df.shape[0]:,} | 總欄數 (Columns): {df.shape[1]}")
    print(f"記憶體佔用: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
    print(f"{'-'*65}")
    
    summary_list = []
    for col in df.columns:
        null_cnt = df[col].isnull().sum()
        null_pct = (null_cnt / len(df)) * 100
        nunique_cnt = df[col].nunique(dropna=True)
        dtype_str = str(df[col].dtype)
        
        top_val = df[col].dropna().mode()
        sample_str = str(top_val.iloc[0])[:35] if not top_val.empty else "N/A"
        
        summary_list.append({
            '欄位名稱': col,
            '資料型態': dtype_str,
            '缺失筆數': f"{null_cnt:,}",
            '缺失率(%)': round(null_pct, 2),
            '不重複值數': f"{nunique_cnt:,}",
            '最高頻樣本值(前35字)': sample_str
        })
    
    print(pd.DataFrame(summary_list).to_string(index=False))

print("開始執行 Step 2-1 全母體資料剖析，請稍候...")
df_post = pd.read_csv(POSTINGS_FILE)
df_skills = pd.read_csv(SKILLS_FILE)

profile_dataframe(df_post, "1. linkedin_job_postings.csv (職缺主表)")
profile_dataframe(df_skills, "2. job_skills.csv (技能標籤表)")

print(f"\n{'='*65}")
print("【資料表剖析】: 3. job_summary.csv (招募文本庫 - 分塊掃描中...)")
total_sum_rows = 0
null_sum_cnt = 0
char_lengths = []
sum_cols = []

for i, chunk in enumerate(pd.read_csv(SUMMARY_FILE, chunksize=100000)):
    if i == 0:
        sum_cols = list(chunk.columns)
    total_sum_rows += len(chunk)
    null_sum_cnt += chunk['job_summary'].isnull().sum()
    char_lengths.extend(chunk['job_summary'].dropna().str.len().tolist())

char_series = pd.Series(char_lengths)
print(f"欄位名稱: {sum_cols}")
print(f"總列數 (Rows): {total_sum_rows:,} | 缺失筆數: {null_sum_cnt:,} ({null_sum_cnt/total_sum_rows*100:.2f}%)")
print(f"字元數統計 -> 最小: {char_series.min():,} | 中位數: {char_series.median():,.0f} | 平均: {char_series.mean():,.0f} | 最大: {char_series.max():,}")

print(f"\n{'='*65}")
print("【主表關鍵類別欄位分佈摘要】")
for target_col in ['job_level', 'job_type', 'search_country']:
    if target_col in df_post.columns:
        print(f"\n--- {target_col} (含缺失值統計) ---")
        vc = df_post[target_col].value_counts(dropna=False).head(10)
        vc_pct = df_post[target_col].value_counts(normalize=True, dropna=False).head(10) * 100
        print(pd.DataFrame({'筆數': vc, '佔比(%)': vc_pct.round(2)}))

print("\n[完成] 剖析報告已同步儲存至 archive 資料夾內的 step2_1_report.txt")