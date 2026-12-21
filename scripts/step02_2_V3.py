import os
import sys
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSTINGS_FILE = os.path.join(BASE_DIR, "linkedin_job_postings.csv")
SKILLS_FILE = os.path.join(BASE_DIR, "job_skills.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step2_2_report_v3.txt")
OUTPUT_FINAL_FILE = os.path.join(BASE_DIR, "step2_final_6classes.csv")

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

print("開始執行 Step 2-2 (v3 邊界修補與純 6 類封板版)...\n")

# 1. 讀取 6 個核心欄位
keep_cols = ['job_link', 'job_title', 'job_level', 'job_type', 'search_country', 'company']
df_post = pd.read_csv(POSTINGS_FILE, usecols=keep_cols)
df_skills = pd.read_csv(SKILLS_FILE, usecols=['job_link', 'job_skills'])

stage1_cnt = len(df_post)
print(f"Stage 1 [原始全量母體]: {stage1_cnt:,} 筆")

# 2. Inner Join 有效技能標籤
df_skills_clean = df_skills.dropna(subset=['job_skills']).copy()
df_merged = pd.merge(df_post, df_skills_clean, on='job_link', how='inner')
stage2_cnt = len(df_merged)
print(f"Stage 2 [具備有效技能標籤之跨表交集]: {stage2_cnt:,} 筆 (留存率 {stage2_cnt/stage1_cnt*100:.2f}%)")

# 3. 精準 IT 白名單 (修補：補上 \b 杜絕 audit/unit/credit manager；限定 it 詞組杜絕英文代名詞 it)
df_merged['title_lower'] = df_merged['job_title'].str.lower().str.strip()
df_merged['company_lower'] = df_merged['company'].fillna('').str.lower().str.strip()

it_pattern = (
    r'\b(?:ai|ml|devops|devsecops|sre|dba|cissp|cism|scrum|agile|cyber|cybersecurity|infosec|qa|ui|ux|erp|sap|soc)\b|'
    r'\bit\s+(?:manager|director|specialist|engineer|analyst|support|technician|admin|administrator|architect|consultant|coordinator|security|systems?|operations|project|program|service|help|infrastructure|network|cloud|audit|risk|governance|compliance|lead|applications?|platform)\b|'
    r'\bhead of it\b|'
    r'software|developer|programmer|full[\s\-]?stack|front[\s\-]?end|back[\s\-]?end|'
    r'data scientist|data analyst|data engineer|machine learning|deep learning|business intelligence|analytics|'
    r'cloud|aws|azure|gcp|network engineer|network admin|systems? engineer|windows engineer|linux|vmware|infrastructure|'
    r'information security|network security|cloud security|application security|security engineer|security analyst|security architect|penetration|'
    r'information technology|technical support|help[\s\-]?desk|service desk|system(?:s)? admin|sysadmin|database|'
    r'\b(?:technical|software|engineering|digital|product|program|project|delivery) manager\b|product owner|scrum master|'
    r'solution(?:s)? architect|enterprise architect|cloud architect|software architect|data architect|business analyst|systems analyst'
)

exclude_pattern = (
    r'nurse|nursing|clinical|medical|pharmac|hospital|patient|dental|therapist|'
    r'construction|civil|mechanical|electrical|structural|chemical|manufacturing|industrial|hvac|'
    r'geotechnical|process engineer|controls? engineer|project engineer|field engineer|quality engineer|'
    r'environmental|aerospace|automotive|petroleum|oil|gas|solar|power plant|mining|metallurg|packaging|'
    r'security guard|security officer|armed security|unarmed security|physical security|patrol|loss prevention|bouncer|'
    r'truck|driver|retail|cashier|chef|cook|restaurant|sales associate|store manager|warehouse|logistics|janitor|custodian'
)

exclude_companies = r'allied universal|securitas|g4s|stantec|\bhdr\b|aecom|jacobs|energy jobline'

is_it = (
    df_merged['title_lower'].str.contains(it_pattern, regex=True, na=False) &
    ~df_merged['title_lower'].str.contains(exclude_pattern, regex=True, na=False) &
    ~df_merged['company_lower'].str.contains(exclude_companies, regex=True, na=False)
)

df_it = df_merged[is_it].copy()
stage3_cnt = len(df_it)
print(f"Stage 3 [精準 IT 白名單與非資訊雜訊排除後]: {stage3_cnt:,} 筆 (佔全母體 {stage3_cnt/stage1_cnt*100:.2f}%)")

# 4. 6 大資訊職務家族分類規則 (將 InfoSec 置於 PM 前以避免 it security manager 被誤歸 PM，並全面補上 \b)
conditions = [
    df_it['title_lower'].str.contains(
        r'cyber|infosec|information security|network security|cloud security|application security|security engineer|security analyst|security architect|\bit security\b|cissp|cism|penetration|soc analyst|compliance|governance|it audit|grc',
        regex=True
    ),
    df_it['title_lower'].str.contains(
        r'\b(?:project|product|program|engineering|delivery|it|technical|it service|it project|it applications?|it systems?) manager\b|\bscrum\b|\bagile\b|product owner|\bhead of it\b',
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
        r'support|help[\s\-]?desk|service desk|technician|administrator|sysadmin|operations|analyst|erp|sap|consultant|information technology|\bit specialist\b|\bit engineer\b|\bit platform\b|\bit coordinator\b|\bit project coordinator\b',
        regex=True
    )
]

choices = [
    '2_資訊安全與合規 (InfoSec)',
    '1_專案與產品管理 (PM/Agile)',
    '3_數據與人工智慧 (Data/AI)',
    '4_雲端與基礎架構 (Cloud/Infra)',
    '5_軟體工程與開發 (Software Dev)',
    '6_IT支援與系統維運 (IT Support/Ops)'
]

df_it['job_family'] = np.select(conditions, choices, default='7_Other_IT (未分類緩衝池)')

print("\n=== Stage 3 全量分類分佈統計 (含緩衝池) ===")
dist = df_it['job_family'].value_counts()
dist_pct = df_it['job_family'].value_counts(normalize=True) * 100
print(pd.DataFrame({'筆數': dist, '佔比(%)': dist_pct.round(2)}))

# 5. 剔除殘餘 Other_IT，封板為最終純 6 大類建模資料集
df_final = df_it[df_it['job_family'] != '7_Other_IT (未分類緩衝池)'].copy()
stage4_cnt = len(df_final)
print(f"\nStage 4 [剔除殘餘緩衝池後之最終純 6 大類建模母體]: {stage4_cnt:,} 筆 (佔 Stage 3 之 {stage4_cnt/stage3_cnt*100:.2f}%)")

dist_final = df_final['job_family'].value_counts()
dist_final_pct = df_final['job_family'].value_counts(normalize=True) * 100
print("\n=== 最終建模用 6 大職務家族樣本結構 ===")
print(pd.DataFrame({'筆數': dist_final, '佔比(%)': dist_final_pct.round(2)}))
print(f"最大類 / 最小類不平衡比: {dist_final.max() / dist_final.min():.2f} : 1")

# 6. 各類別純度抽檢 (PM 印出前 10 大確認 audit/unit/credit manager 已全數清除)
print("\n=== 各職務家族高頻職稱純度抽檢 ===")
for fam in sorted(choices):
    sub = df_final[df_final['job_family'] == fam]
    top_n = 10 if fam.startswith('1_') else 5
    top_dict = sub['title_lower'].value_counts().head(top_n).to_dict()
    print(f"\n[{fam}] (共 {len(sub):,} 筆): {top_dict}")

# 7. 美國境內子集規模
us_final_cnt = (df_final['search_country'] == 'United States').sum()
print(f"\n=== 美國境內子集規模 (純 6 類) ===")
print(f"美國境內筆數: {us_final_cnt:,} 筆 (佔最終建模母體 {us_final_cnt/stage4_cnt*100:.2f}%)")

# 匯出最終封板檔
df_final.drop(columns=['title_lower', 'company_lower']).to_csv(OUTPUT_FINAL_FILE, index=False)
print(f"\n[完成] 最終封板資料集 (純 6 大類) 已匯出至: {OUTPUT_FINAL_FILE}")
print(f"[完成] v3 封板報表已儲存至: {REPORT_FILE}")