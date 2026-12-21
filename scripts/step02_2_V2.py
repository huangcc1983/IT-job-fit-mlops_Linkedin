import os
import sys
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSTINGS_FILE = os.path.join(BASE_DIR, "linkedin_job_postings.csv")
SKILLS_FILE = os.path.join(BASE_DIR, "job_skills.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step2_2_report_v2.txt")
OUTPUT_IT_FILE = os.path.join(BASE_DIR, "step2_cleaned_it_jobs_v2.csv")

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

print("開始執行 Step 2-2 (v2 精準純化版) 欄位精簡、IT 靶區降維與職務家族驗證...\n")

# 1. 僅讀取 Step 2-1 確認保留之 6 個核心欄位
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

# 3. 資訊與管理職類精準白名單過濾 (移除無前綴的泛稱 engineer 與 security)
df_merged['title_lower'] = df_merged['job_title'].str.lower().str.strip()
df_merged['company_lower'] = df_merged['company'].fillna('').str.lower().str.strip()

it_pattern = (
    r'\b(?:it|ai|ml|devops|devsecops|sre|dba|cissp|cism|scrum|agile|cyber|cybersecurity|infosec|qa|ui|ux|erp|sap|soc)\b|'
    r'software|developer|programmer|full[\s\-]?stack|front[\s\-]?end|back[\s\-]?end|'
    r'data scientist|data analyst|data engineer|machine learning|deep learning|business intelligence|analytics|'
    r'cloud|aws|azure|gcp|network engineer|network admin|systems? engineer|windows engineer|linux|vmware|infrastructure|'
    r'information security|network security|cloud security|application security|security engineer|security analyst|security architect|penetration|'
    r'information technology|technical support|help[\s\-]?desk|service desk|system(?:s)? admin|sysadmin|database|'
    r'(?:it|technical|software|engineering|digital|product|program|project|delivery) manager|product owner|scrum master|'
    r'solution(?:s)? architect|enterprise architect|cloud architect|software architect|data architect|business analyst|systems analyst'
)

# 強化黑名單：精準排除土木/製造/能源/化工傳統工程與實體保全警衛
exclude_pattern = (
    r'nurse|nursing|clinical|medical|pharmac|hospital|patient|dental|therapist|'
    r'construction|civil|mechanical|electrical|structural|chemical|manufacturing|industrial|hvac|'
    r'geotechnical|process engineer|controls? engineer|project engineer|field engineer|quality engineer|'
    r'environmental|aerospace|automotive|petroleum|oil|gas|solar|power plant|mining|metallurg|packaging|'
    r'security guard|security officer|armed security|unarmed security|physical security|patrol|loss prevention|bouncer|'
    r'truck|driver|retail|cashier|chef|cook|restaurant|sales associate|store manager|warehouse|logistics|janitor|custodian'
)

# 額外剔除明確的非資訊實體保全與純土木工程顧問公司雜訊
exclude_companies = r'allied universal|securitas|g4s|stantec|\bhdr\b|aecom|jacobs|energy jobline'

is_it = (
    df_merged['title_lower'].str.contains(it_pattern, regex=True, na=False) &
    ~df_merged['title_lower'].str.contains(exclude_pattern, regex=True, na=False) &
    ~df_merged['company_lower'].str.contains(exclude_companies, regex=True, na=False)
)

df_it = df_merged[is_it].copy()
stage3_cnt = len(df_it)
print(f"Stage 3 [精準 IT 白名單與非資訊雜訊排除後]: {stage3_cnt:,} 筆 (佔全母體 {stage3_cnt/stage1_cnt*100:.2f}%)")

# 4. 6 大資訊職務家族精準分類規則
conditions = [
    df_it['title_lower'].str.contains(
        r'project manager|product manager|program manager|engineering manager|delivery manager|it manager|technical manager|scrum|agile|product owner',
        regex=True
    ),
    df_it['title_lower'].str.contains(
        r'cyber|infosec|information security|network security|cloud security|application security|security engineer|security analyst|security architect|cissp|cism|penetration|soc analyst|compliance|governance|it audit|grc',
        regex=True
    ),
    df_it['title_lower'].str.contains(
        r'\bdata\b|\bai\b|\bml\b|machine learning|deep learning|analytics|\bbi\b|business intelligence|scientist',
        regex=True
    ),
    df_it['title_lower'].str.contains(
        r'cloud|aws|azure|gcp|devops|devsecops|sre|site reliability|network|infrastructure|systems? engineer|windows engineer|linux|vmware|virtualization|dba|database|platform engineer',
        regex=True
    ),
    df_it['title_lower'].str.contains(
        r'software|developer|programmer|full[\s\-]?stack|front[\s\-]?end|back[\s\-]?end|web|mobile|ios|android|java|python|\.net|architect|\bqa\b|test|automation|\bui\b|\bux\b',
        regex=True
    ),
    df_it['title_lower'].str.contains(
        r'support|help[\s\-]?desk|service desk|technician|administrator|sysadmin|operations|analyst|erp|sap|consultant|information technology|it specialist',
        regex=True
    )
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

print("\n=== 6 大資訊職務家族分佈統計 (v2 純化版) ===")
dist = df_it['job_family'].value_counts()
dist_pct = df_it['job_family'].value_counts(normalize=True) * 100
print(pd.DataFrame({'筆數': dist, '佔比(%)': dist_pct.round(2)}))

other_pct = dist_pct.get('7_Other_IT (未分類緩衝池)', 0)
print(f"\n[分類覆蓋率檢核] 未分類緩衝池 (Other_IT) 佔比: {other_pct:.2f}%")
print("前 15 大未分類職稱 (供檢視殘餘緩衝池):")
print(df_it[df_it['job_family'] == '7_Other_IT (未分類緩衝池)']['title_lower'].value_counts().head(15))

# 5. 各職務家族純度抽檢 (印出每類前 5 大職稱驗證無誤抓)
print("\n=== 各職務家族前 5 大職稱純度抽檢 ===")
for fam in choices:
    sub = df_it[df_it['job_family'] == fam]
    top5 = sub['title_lower'].value_counts().head(5).to_dict()
    print(f"\n[{fam}] (共 {len(sub):,} 筆): {top5}")

# 6. 檢視美國境內子集規模
us_it_cnt = (df_it['search_country'] == 'United States').sum()
print(f"\n=== 後續子分析規模預估 ===")
print(f"IT 職缺中位於美國境內 (United States) 筆數: {us_it_cnt:,} 筆 (佔 IT 靶區 {us_it_cnt/stage3_cnt*100:.2f}%)")

# 7. 匯出純化後之 6 大類別正式建模資料集 (僅保留已完成歸類之純淨 IT 職缺，或視需要全數保留供檢核)
df_it.drop(columns=['title_lower', 'company_lower']).to_csv(OUTPUT_IT_FILE, index=False)
print(f"\n[完成] v2 純化資料集已匯出至: {OUTPUT_IT_FILE}")
print(f"[完成] v2 報表已儲存至: {REPORT_FILE}")