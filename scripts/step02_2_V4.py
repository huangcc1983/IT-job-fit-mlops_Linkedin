import os
import sys
from collections import Counter
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSTINGS_FILE = os.path.join(BASE_DIR, "linkedin_job_postings.csv")
SKILLS_FILE = os.path.join(BASE_DIR, "job_skills.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step2_2_report_v4.txt")
OUTPUT_FINAL_FILE = os.path.join(BASE_DIR, "step2_final_6classes_v4.csv")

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

print("開始執行 Step 2-2 (v4 跨欄位技能淨化與欄位精簡封板版)...\n")

# 1. 讀取 6 個欄位 (含 job_type 供記錄近零變異證據後剔除)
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

# 3. 精準 IT 白名單與非資訊職稱/公司排除 (沿用 v3 驗證邏輯)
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
print(f"Stage 3 [精準 IT 職稱白名單與非資訊雜訊排除後]: {stage3_cnt:,} 筆 (佔全母體 {stage3_cnt/stage1_cnt*100:.2f}%)")

# 4. 6 大資訊職務家族分類規則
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

# Stage 4: 剔除殘餘 Other_IT
other_cnt = int((df_it['job_family'] == '7_Other_IT (未分類緩衝池)').sum())
df_stage4 = df_it[df_it['job_family'] != '7_Other_IT (未分類緩衝池)'].copy()
stage4_cnt = len(df_stage4)
print(f"Stage 4 [剔除殘餘 Other_IT ({other_cnt:,} 筆 / {other_cnt/stage3_cnt*100:.2f}%) 後之 6 大類]: {stage4_cnt:,} 筆")

# 5. Stage 5 (V4 核心修正)：跨欄位技能檢核，剔除泛稱 PM / Engineering Manager 中隱藏的營建、傳統工程與臨床醫療雜訊
skills_lower = df_stage4['job_skills'].fillna('').str.lower()
pm_mask = df_stage4['job_family'] == '1_專案與產品管理 (PM/Agile)'

non_it_pm_skills = (
    r'construction management|commercial construction|residential construction|\bconstruction\b|'
    r'general contracting|subcontract|\bosha\b|blueprint|procore|primavera p6|'
    r'civil engineering|structural engineering|mechanical engineering|electrical engineering|'
    r'\bmep\b|\bhvac\b|excavation|concrete|autocad|revit|real estate development|property management|'
    r'clinical trials?|patient care'
)

# 保護名單：僅保護職稱明確含 IT/軟體/數據/雲端/資安/敏捷詞彙者 (移除泛稱 engineering manager 以防誤放營建工程主管)
explicit_it_title = (
    r'\bit\b|information technology|software|data|cloud|cyber|infosec|digital|agile|scrum|'
    r'technical|systems?|network|\berp\b|\bsap\b|devops|\bai\b|\bml\b|web|mobile|application|platform|infrastructure'
)

drop_pm_mask = (
    pm_mask &
    skills_lower.str.contains(non_it_pm_skills, regex=True, na=False) &
    ~df_stage4['title_lower'].str.contains(explicit_it_title, regex=True, na=False)
)

dropped_pm_cnt = int(drop_pm_mask.sum())
df_final = df_stage4[~drop_pm_mask].copy().reset_index(drop=True)
stage5_cnt = len(df_final)

print(f"Stage 5 [剔除隱藏營建/傳統工程/臨床 PM ({dropped_pm_cnt:,} 筆) 後之最終封板母體]: {stage5_cnt:,} 筆 (佔原始母體 {stage5_cnt/stage1_cnt*100:.2f}%)")

# 6. 欄位近零變異檢核與精簡 (記錄 job_type 分佈後正式剔除)
print("\n=== 欄位近零變異檢核：job_type 分佈 (檢核後剔除) ===")
jt_vc = df_final['job_type'].value_counts(dropna=False)
jt_pct = (jt_vc / stage5_cnt * 100).round(2)
print(pd.DataFrame({'筆數': jt_vc, '佔比(%)': jt_pct}))
df_final = df_final.drop(columns=['job_type', 'title_lower', 'company_lower'])
print("[欄位精簡] 已正式剔除近零變異欄位 job_type，最終保留欄位:", list(df_final.columns))

# 7. 輸出最終 6 大類樣本結構與美國子集規模
dist_final = df_final['job_family'].value_counts()
dist_final_pct = df_final['job_family'].value_counts(normalize=True) * 100
print("\n=== 最終封板 6 大職務家族樣本結構 (v4) ===")
print(pd.DataFrame({'筆數': dist_final, '佔比(%)': dist_final_pct.round(2)}))
print(f"最大類 / 最小類不平衡比: {dist_final.max() / dist_final.min():.2f} : 1")

us_final_cnt = int((df_final['search_country'] == 'United States').sum())
print(f"\n=== 美國境內子集規模 (v4 封板) ===")
print(f"美國境內筆數: {us_final_cnt:,} 筆 (佔最終建模母體 {us_final_cnt/stage5_cnt*100:.2f}%)")

# 8. 封板停損條件驗證：檢視 PM 與 IT 支援類 Top 15 高頻技能是否已無非資訊產業詞彙
print("\n=== 封板純度驗證：1_PM/Agile 與 6_IT支援與系統維運 Top 15 高頻技能 ===")
for target_fam in ['1_專案與產品管理 (PM/Agile)', '6_IT支援與系統維運 (IT Support/Ops)']:
    sub = df_final[df_final['job_family'] == target_fam]
    sk_cnt = Counter()
    for s in sub['job_skills'].dropna():
        sk_cnt.update(set(t.strip().lower() for t in str(s).split(',') if t.strip()))
    print(f"\n[{target_fam}] (母體 {len(sub):,} 筆):")
    for rank, (sk, c) in enumerate(sk_cnt.most_common(15), 1):
        print(f"  {rank:2d}. {sk:32s} : {c:5,} 筆 ({c/len(sub)*100:5.2f}%)")

# 匯出唯一乾淨封板檔
df_final.to_csv(OUTPUT_FINAL_FILE, index=False)
print(f"\n[完成] Step 2 唯一乾淨封板資料集已匯出至: {OUTPUT_FINAL_FILE}")
print(f"[完成] v4 封板報表已儲存至: {REPORT_FILE}")