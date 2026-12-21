import os
import sys
import re
from collections import Counter
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "step2_final_6classes.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step3_1_skills_eda_report.txt")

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

print("開始執行 Step 3-1：純 6 類 IT 靶區技能詞彙剖析與證照基準覆蓋率檢核...\n")

df = pd.read_csv(INPUT_FILE)
total_rows = len(df)
print(f"載入封板資料集筆數: {total_rows:,} 筆")

# 1. 檢視 job_level 與 job_type 結構
print("\n=== 1. 職級 (job_level) 與工作型態 (job_type) 分佈 ===")
print("\n[job_level]:")
print(df['job_level'].value_counts(dropna=False))
print("\n[job_type]:")
print(df['job_type'].value_counts(dropna=False))

# 2. 解析 job_skills 技能標籤 (逗號分隔)
all_skills_counter = Counter()
family_skills_counter = {}
skill_counts_per_job = []

for fam, group in df.groupby('job_family'):
    fam_counter = Counter()
    for s in group['job_skills'].dropna():
        tokens = [t.strip().lower() for t in str(s).split(',') if t.strip()]
        unique_tokens = set(tokens)
        skill_counts_per_job.append(len(unique_tokens))
        all_skills_counter.update(unique_tokens)
        fam_counter.update(unique_tokens)
    family_skills_counter[fam] = fam_counter

s_len = pd.Series(skill_counts_per_job)
print("\n=== 2. 技能詞彙量與每筆職缺技能數分佈 ===")
print(f"不重複技能標籤總數 (Unique Skills): {len(all_skills_counter):,} 種")
print(f"每筆職缺平均技能數: {s_len.mean():.2f} | 中位數: {s_len.median():.1f} | P25: {s_len.quantile(0.25):.1f} | P75: {s_len.quantile(0.75):.1f} | 最大值: {s_len.max()}")

for min_freq in [50, 100, 300, 500, 1000]:
    cnt = sum(1 for _, v in all_skills_counter.items() if v >= min_freq)
    print(f"  出現次數 >= {min_freq:4d} 筆之技能數: {cnt:,} 種")

print("\n=== 3. 全 IT 靶區前 30 大高頻技能 ===")
for rank, (skill, cnt) in enumerate(all_skills_counter.most_common(30), 1):
    print(f"  {rank:2d}. {skill:35s} : {cnt:6,} 筆 ({cnt/total_rows*100:5.2f}%)")

print("\n=== 4. 各職務家族 Top 15 高頻技能 (含 PM / BA 資訊純度稽核) ===")
for fam in sorted(family_skills_counter.keys()):
    fam_total = (df['job_family'] == fam).sum()
    print(f"\n[{fam}] (母體 {fam_total:,} 筆):")
    for rank, (skill, cnt) in enumerate(family_skills_counter[fam].most_common(15), 1):
        print(f"  {rank:2d}. {skill:35s} : {cnt:6,} 筆 ({cnt/fam_total*100:5.2f}%)")

# 5. 核心國際證照字典 (基準測試：僅掃描 job_skills 欄位，作為 Step 3-2 掃描 5GB 文本前的對照基準)
cert_patterns = {
    # 專案與治理 (PM / Agile / IT Service)
    'PMP': r'\bpmp\b|project management professional',
    'CAPM': r'\bcapm\b',
    'CSM_Scrum': r'\bcsm\b|\bpsm\b|certified scrum\s*master|professional scrum master|\bsafe\b',
    'ITIL': r'\bitil\b',
    'PRINCE2': r'\bprince2\b',
    'Six_Sigma': r'six sigma|lean six sigma|green belt|black belt',
    # 資安與稽核 (InfoSec / GRC)
    'CISSP': r'\bcissp\b',
    'CISM': r'\bcism\b',
    'CISA': r'\bcisa\b',
    'CompTIA_Security+': r'security\+|security plus|\bsec\+\b',
    'CEH': r'\bceh\b|certified ethical hacker',
    'ISO_27001': r'iso[\s/\-]*iec[\s\-]*27001|iso[\s\-]*27001',
    'ISO_42001': r'iso[\s/\-]*iec[\s\-]*42001|iso[\s\-]*42001',
    'CCSP': r'\bccsp\b',
    'OSCP': r'\boscp\b',
    'CRISC': r'\bcrisc\b',
    'GIAC_GSEC': r'\bgiac\b|\bgsec\b|\bgcih\b',
    # 雲端與網路基礎架構 (Cloud / Network / Infra)
    'AWS_Cert': r'aws certified|solutions architect|aws certification',
    'Azure_Cert': r'azure certified|az-900|az-104|az-305|microsoft certified.*azure',
    'GCP_Cert': r'google cloud certified|gcp certified|professional cloud architect',
    'CCNA': r'\bccna\b',
    'CCNP': r'\bccnp\b',
    'CompTIA_Network+': r'network\+|network plus|\bnet\+\b',
    'CompTIA_A+': r'comptia a\+|(?<!\w)a\+ cert',
    'CKA_K8s': r'\bcka\b|\bckad\b|certified kubernetes',
    'VMware_VCP': r'\bvcp\b|vmware certified',
    'RHCE_RHCSA': r'\brhce\b|\brhcsa\b',
    # 數據與軟體 (Data / Dev / ERP)
    'CFA_Data_Misc': r'databricks certified|snowflake.*cert|tableau.*cert|power bi.*cert',
    'Salesforce_Cert': r'salesforce certified',
    'SAP_Cert': r'sap certified',
}

skills_lower = df['job_skills'].fillna('').str.lower()
print("\n=== 5. 核心證照字典於 job_skills 欄位之基準捕獲率 (未掃描 5GB job_summary 前) ===")
cert_hits = {}
any_cert_mask = pd.Series(False, index=df.index)

for cert_name, pat in cert_patterns.items():
    mask = skills_lower.str.contains(pat, regex=True, na=False)
    cnt = int(mask.sum())
    cert_hits[cert_name] = cnt
    any_cert_mask = any_cert_mask | mask

for cert_name, cnt in sorted(cert_hits.items(), key=lambda x: x[1], reverse=True):
    print(f"  {cert_name:22s} : {cnt:6,} 筆 ({cnt/total_rows*100:5.2f}%)")

print(f"\n[總計] 僅靠 job_skills 欄位即含至少 1 張目標證照之職缺: {any_cert_mask.sum():,} 筆 ({any_cert_mask.mean()*100:.2f}%)")
print(f"\n[完成] Step 3-1 報表已儲存至: {REPORT_FILE}")