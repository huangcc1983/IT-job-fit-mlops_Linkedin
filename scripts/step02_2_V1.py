import os
import sys
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSTINGS_FILE = os.path.join(BASE_DIR, "linkedin_job_postings.csv")
SKILLS_FILE = os.path.join(BASE_DIR, "job_skills.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step2_2_report.txt")
OUTPUT_IT_FILE = os.path.join(BASE_DIR, "step2_cleaned_it_jobs.csv")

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

print("開始執行 Step 2-2 欄位精簡、IT 靶區降維與職務家族驗證...\n")

# 1. 僅讀取 Step 2-1 確認保留之 6 個核心欄位 (剔除 8 個冗餘欄位)
keep_cols = ['job_link', 'job_title', 'job_level', 'job_type', 'search_country', 'company']
df_post = pd.read_csv(POSTINGS_FILE, usecols=keep_cols)
df_skills = pd.read_csv(SKILLS_FILE, usecols=['job_link', 'job_skills'])

stage1_cnt = len(df_post)
print(f"Stage 1 [原始全量母體]: {stage1_cnt:,} 筆")

# 2. 剔除 job_skills 空值並與主表執行 Inner Join
df_skills_clean = df_skills.dropna(subset=['job_skills']).copy()
df_merged = pd.merge(df_post, df_skills_clean, on='job_link', how='inner')
stage2_cnt = len(df_merged)
print(f"Stage 2 [具備有效技能標籤之跨表交集]: {stage2_cnt:,} 筆 (留存率 {stage2_cnt/stage1_cnt*100:.2f}%)")

# 3. 資訊與管理職類白名單降維過濾
df_merged['title_lower'] = df_merged['job_title'].str.lower().str.strip()

it_pattern = (
    r'\b(?:it|ai|ml|devops|devsecops|sre|dba|cissp|cism|scrum|agile|cyber|cybersecurity|qa|ui|ux|erp|sap)\b|'
    r'software|developer|engineer|data scientist|data analyst|data engineer|machine learning|'
    r'cloud|network|security|information technology|project manager|product manager|'
    r'program manager|system administrator|systems analyst|business analyst|database|architect'
)
# 排除明確非資訊領域的 engineer / analyst / manager 干擾詞
exclude_pattern = (
    r'nurse|nursing|clinical|medical|pharmac|hospital|patient|'
    r'construction|civil|mechanical|electrical|structural|chemical|manufacturing|industrial|hvac|'
    r'truck|driver|retail|cashier|chef|cook|restaurant|sales associate|store manager|warehouse|logistics'
)

is_it = df_merged['title_lower'].str.contains(it_pattern, regex=True, na=False) & \
        ~df_merged['title_lower'].str.contains(exclude_pattern, regex=True, na=False)

df_it = df_merged[is_it].copy()
stage3_cnt = len(df_it)
print(f"Stage 3 [資訊與管理職類白名單過濾後]: {stage3_cnt:,} 筆 (佔全母體 {stage3_cnt/stage1_cnt*100:.2f}%)")

# 4. 6 大資訊職務家族分類規則 (依職能專屬性與管理優先級排序)
conditions = [
    df_it['title_lower'].str.contains(r'project manager|product manager|program manager|scrum|agile|delivery manager|it manager|product owner', regex=True),
    df_it['title_lower'].str.contains(r'security|cyber|infosec|cissp|cism|penetration|soc analyst|compliance|governance|audit', regex=True),
    df_it['title_lower'].str.contains(r'\bdata\b|\bai\b|\bml\b|machine learning|deep learning|analytics|\bbi\b|business intelligence|scientist', regex=True),
    df_it['title_lower'].str.contains(r'cloud|aws|azure|gcp|devops|devsecops|sre|network|infrastructure|linux|vmware|virtualization|dba|database', regex=True),
    df_it['title_lower'].str.contains(r'software|developer|programmer|full stack|frontend|backend|web|mobile|ios|android|java|python|\.net|architect|\bqa\b|test|automation', regex=True),
    df_it['title_lower'].str.contains(r'support|help desk|helpdesk|service desk|technician|administrator|sysadmin|operations|analyst|erp|sap|consultant', regex=True)
]

choices = [
    '1_專案與產品管理 (PM/Agile)',
    '2_資訊安全與合規 (InfoSec)',
    '3_數據與人工智慧 (Data/AI)',
    '4_雲端與基礎架構 (Cloud/Infra)',
    '5_軟體工程與開發 (Software Dev)',
    '6_IT支援與系統維運 (IT Support/Ops)'
]

df_it['job_family'] = np.select(conditions, choices, default='7_Other_IT (未分類緩衝池)')

print("\n=== 6 大資訊職務家族分佈統計 ===")
dist = df_it['job_family'].value_counts()
dist_pct = df_it['job_family'].value_counts(normalize=True) * 100
print(pd.DataFrame({'筆數': dist, '佔比(%)': dist_pct.round(2)}))

other_pct = dist_pct.get('7_Other_IT (未分類緩衝池)', 0)
print(f"\n[分類覆蓋率檢核] 未分類緩衝池 (Other_IT) 佔比: {other_pct:.2f}%")
if other_pct > 10:
    print("列出前 15 大未分類職稱供微調關鍵字或決定是否擴增為 7 類：")
    print(df_it[df_it['job_family'] == '7_Other_IT (未分類緩衝池)']['title_lower'].value_counts().head(15))

# 5. 檢視美國境內子集規模 (供後續薪資 EDA 評估)
us_it_cnt = (df_it['search_country'] == 'United States').sum()
print(f"\n=== 後續子分析規模預估 ===")
print(f"IT 職缺中位於美國境內 (United States) 筆數: {us_it_cnt:,} 筆 (佔 IT 靶區 {us_it_cnt/stage3_cnt*100:.2f}%)")

# 6. 檢視 IT 靶區前 20 大刊登公司分佈 (評估獵頭雜訊與是否啟動 S&P 500 分析)
print(f"\n=== IT 靶區前 20 大刊登公司分佈 (評估雇主純度) ===")
comp_vc = df_it['company'].value_counts(dropna=False).head(20)
comp_pct = (comp_vc / stage3_cnt * 100).round(2)
print(pd.DataFrame({'職缺數': comp_vc, '佔IT靶區(%)': comp_pct}))

# 匯出清洗後資料集
df_it.drop(columns=['title_lower']).to_csv(OUTPUT_IT_FILE, index=False)
print(f"\n[完成] 降維後之 IT 資料集已匯出至: {OUTPUT_IT_FILE}")
print(f"[完成] 報表已儲存至: {REPORT_FILE}")