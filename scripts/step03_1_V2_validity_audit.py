import os
import sys
import re
import time
from collections import Counter, defaultdict
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "step2_final_6classes_v4.csv")
SUMMARY_FILE = os.path.join(BASE_DIR, "job_summary.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step3_1_V2_validity_report.txt")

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
t0 = time.time()
print("開始執行 Step 3-1 (V2 效度優先版)：v4 純淨母體深度稽核 + 同義詞正規化 + 5,000 筆長文 KWIC 精準度抽檢...\n")

df = pd.read_csv(INPUT_FILE)
total_rows = len(df)
print(f"載入 v4 封板資料集: {total_rows:,} 筆 | 欄位: {list(df.columns)}")

# ==========================================
# 1. 深度純度複檢：1_PM/Agile 前 15 大職稱與 Top 16~35 技能
# ==========================================
pm_df = df[df['job_family'] == '1_專案與產品管理 (PM/Agile)']
print(f"\n=== 1. 1_PM/Agile 深度純度複檢 (母體 {len(pm_df):,} 筆) ===")
print("[前 15 大職稱]:")
for title, cnt in pm_df['job_title'].str.lower().str.strip().value_counts().head(15).items():
    print(f"  {title:38s} : {cnt:5,} 筆")

pm_raw_skills = Counter()
for s in pm_df['job_skills'].dropna():
    pm_raw_skills.update(set(t.strip().lower() for t in str(s).split(',') if t.strip()))
print("\n[Top 16 ~ 35 高頻技能 (檢查是否殘留行銷/財務/製造等次級非 IT 雜訊)]:")
for rank, (sk, cnt) in enumerate(pm_raw_skills.most_common(35)[15:], 16):
    print(f"  {rank:2d}. {sk:32s} : {cnt:5,} 筆 ({cnt/len(pm_df)*100:5.2f}%)")

# ==========================================
# 2. 技能同義詞標準化歸併 (Synonym Normalization) 效度驗證
# ==========================================
SYNONYM_MAP = {
    'problemsolving': 'problem solving',
    'problem-solving': 'problem solving',
    'problem solving skills': 'problem solving',
    'communication skills': 'communication',
    'verbal communication': 'communication',
    'written communication': 'communication',
    'cyber security': 'cybersecurity',
    'information security management': 'information security',
    'infosec': 'information security',
    'amazon web services': 'aws',
    'amazon web services (aws)': 'aws',
    'microsoft azure': 'azure',
    'google cloud platform': 'gcp',
    'google cloud platform (gcp)': 'gcp',
    'google cloud': 'gcp',
    'k8s': 'kubernetes',
    'agile methodologies': 'agile',
    'agile methodology': 'agile',
    'team work': 'teamwork',
    'time-management': 'time management',
    'ci/cd': 'cicd',
    'continuous integration': 'cicd',
    'ml': 'machine learning',
    'ai': 'artificial intelligence',
    'bi': 'business intelligence',
    'powerbi': 'power bi',
    'js': 'javascript',
    'ts': 'typescript',
    'data analytics': 'data analysis',
}

def normalize_skill(raw_token):
    t = re.sub(r'\s+', ' ', raw_token.strip().lower())
    return SYNONYM_MAP.get(t, t)

raw_counter = Counter()
norm_counter = Counter()
for s in df['job_skills'].dropna():
    raw_set = set(t.strip().lower() for t in str(s).split(',') if t.strip())
    norm_set = set(normalize_skill(t) for t in raw_set)
    raw_counter.update(raw_set)
    norm_counter.update(norm_set)

print("\n=== 2. 技能詞彙標準化歸併前後對比 ===")
print(f"原始不重複技能數: {len(raw_counter):,} 種 -> 正規化後: {len(norm_counter):,} 種")
for min_freq in [100, 300, 500, 1000]:
    r_c = sum(1 for _, v in raw_counter.items() if v >= min_freq)
    n_c = sum(1 for _, v in norm_counter.items() if v >= min_freq)
    print(f"  出現 >= {min_freq:4d} 筆技能數: 原始 {r_c:,} 種 -> 正規化後 {n_c:,} 種")

print("\n[正規化後全 IT 靶區 Top 25 高頻技能]:")
for rank, (sk, cnt) in enumerate(norm_counter.most_common(25), 1):
    print(f"  {rank:2d}. {sk:30s} : {cnt:6,} 筆 ({cnt/total_rows*100:5.2f}%)")

# ==========================================
# 3. 嚴謹版 30 項國際證照字典於 v4 job_skills 基準與構念效度交叉檢核
# ==========================================
cert_patterns = {
    'cert_PMP': r'\bpmp\b|project management professional',
    'cert_CAPM': r'\bcapm\b',
    'cert_Scrum_Agile': r'certified scrum\s*master|professional scrum master|\bpsm\s*[1i]?\b|scaled agile framework|safe\s+(?:agilist|scrum|popm|cert|agile)',
    'cert_ITIL': r'\bitil\b',
    'cert_PRINCE2': r'\bprince\s*2\b',
    'cert_Six_Sigma': r'six sigma|lean six sigma|green belt|black belt',
    'cert_CISSP': r'\bcissp\b',
    'cert_CISM': r'\bcism\b',
    'cert_CISA': r'\bcisa\b',
    'cert_CompTIA_SecPlus': r'security\+|security plus|\bsec\+\b',
    'cert_CEH': r'\bceh\b|certified ethical hacker',
    'cert_ISO_27001': r'iso[\s/\-]*iec[\s\-]*27001|iso[\s\-]*27001',
    'cert_ISO_42001': r'iso[\s/\-]*iec[\s\-]*42001|iso[\s\-]*42001',
    'cert_CCSP': r'\bccsp\b',
    'cert_OSCP': r'\boscp\b',
    'cert_CRISC': r'\bcrisc\b',
    'cert_GIAC_GSEC': r'\bgiac\b|\bgsec\b|\bgcih\b|\bgpen\b',
    'cert_AWS': r'aws certified|aws[\s\-]+(?:solutions architect|developer|sysops|devops|cloud practitioner)|aws certification',
    'cert_Azure': r'azure certified|microsoft certified.*azure|\baz-(?:900|104|204|305|400|500)\b|azure[\s\-]+(?:solutions architect|administrator|fundamentals)',
    'cert_GCP': r'google cloud certified|gcp certified|google[\s\-]+(?:professional cloud architect|associate cloud engineer|professional data engineer)',
    'cert_CCNA': r'\bccna\b',
    'cert_CCNP': r'\bccnp\b',
    'cert_CompTIA_NetPlus': r'network\+|network plus|\bnet\+\b',
    'cert_CompTIA_APlus': r'comptia a\+|(?<!\w)a\+\s*cert',
    'cert_CKA_K8s': r'\bcka\b|\bckad\b|\bcks\b|certified kubernetes',
    'cert_VMware_VCP': r'\bvcp\b|vmware certified',
    'cert_RHCE_RHCSA': r'\brhce\b|\brhcsa\b',
    'cert_Data_BI': r'databricks certified|snowflake.*cert|snowpro|tableau.*cert|power bi.*cert|\bpl-300\b|\bdp-(?:100|203|900)\b',
    'cert_Salesforce': r'salesforce certified',
    'cert_SAP': r'sap certified',
}

skills_lower = df['job_skills'].fillna('').str.lower()
cert_df = pd.DataFrame(index=df.index)
print("\n=== 3. 嚴謹版 30 項證照於 v4 job_skills 之基準捕獲率 (未掃描 5GB 長文前) ===")
cert_counts = {}
for col, pat in cert_patterns.items():
    eff_pat = pat + r'|\bcsm\b' if col == 'cert_Scrum_Agile' else pat
    mask = skills_lower.str.contains(eff_pat, regex=True, na=False)
    cert_df[col] = mask.astype(np.int8)
    cert_counts[col] = int(mask.sum())

for col, cnt in sorted(cert_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {col:22s} : {cnt:5,} 筆 ({cnt/total_rows*100:5.2f}%)")

any_cert_base = int((cert_df.sum(axis=1) > 0).sum())
print(f"\n[v4 基準總計] 僅靠 job_skills 即含至少 1 張嚴謹版證照: {any_cert_base:,} 筆 ({any_cert_base/total_rows*100:.2f}%)")

# 構念效度檢核：各代表性證照在 6 大職務家族的分佈比例 (%)
print("\n=== 4. 構念效度交叉檢核：前 12 大證照於 6 大職務家族之集中度 (%) ===")
top12_certs = [k for k, _ in sorted(cert_counts.items(), key=lambda x: x[1], reverse=True)[:12]]
ct = cert_df[top12_certs].groupby(df['job_family']).sum().T
ct_pct = (ct.div(ct.sum(axis=1), axis=0) * 100).round(1)
ct_pct.columns = [c.split('_')[0] + '_' + c.split('(')[1].replace(')', '') for c in ct_pct.columns]
print(ct_pct.to_string())

# ==========================================
# 5. KWIC (Key Word In Context) 實文精準度抽檢 (抽樣 5,000 筆 IT 招募長文)
# ==========================================
SAMPLE_TARGET = 5000
target_links = set(df['job_link'])
us_links = set(df.loc[df['search_country'] == 'United States', 'job_link'])

compiled_certs = {k: re.compile(v, re.IGNORECASE) for k, v in cert_patterns.items()}
sal_context_pat = re.compile(r'(?:salary|compensation|pay|base|annual|range|earning).{0,65}', re.IGNORECASE)
sal_range_pat = re.compile(r'\$\s*([4-9]\d|[1-4]\d\d),(\d{3})(?:\.\d{2})?\s*(?:-|–|—|to)\s*\$?\s*([4-9]\d|[1-4]\d\d),(\d{3})', re.IGNORECASE)
sal_k_pat = re.compile(r'\$\s*([4-9]\d|[1-4]\d\d)\s*k\s*(?:-|–|—|to)\s*\$?\s*([4-9]\d|[1-4]\d\d)\s*k\b', re.IGNORECASE)

def get_kwic(text, match, window=45):
    s = max(0, match.start() - window)
    e = min(len(text), match.end() + window)
    return re.sub(r'\s+', ' ', text[s:e]).strip()

cert_kwic_samples = defaultdict(list)
cert_sample_hits = Counter()
salary_kwic_samples = []
salary_sample_hits = 0
collected_it = 0
scanned_rows = 0

print(f"\n=== 5. 開始抽樣 {SAMPLE_TARGET:,} 筆 IT 招募長文執行 KWIC 正則誤報抽檢 ===")
for chunk in pd.read_csv(SUMMARY_FILE, usecols=['job_link', 'job_summary'], chunksize=50000):
    scanned_rows += len(chunk)
    sub = chunk[chunk['job_link'].isin(target_links)]
    for link, raw_text in zip(sub['job_link'], sub['job_summary'].fillna('')):
        txt = str(raw_text)
        collected_it += 1
        for col, creg in compiled_certs.items():
            m = creg.search(txt)
            if m:
                cert_sample_hits[col] += 1
                if len(cert_kwic_samples[col]) < 2:
                    cert_kwic_samples[col].append(get_kwic(txt, m))
        if link in us_links and '$' in txt:
            for ctx in sal_context_pat.finditer(txt):
                snippet = ctx.group(0)
                m1 = sal_range_pat.search(snippet)
                m2 = sal_k_pat.search(snippet) if not m1 else None
                if m1:
                    lo, hi = int(m1.group(1)+m1.group(2)), int(m1.group(3)+m1.group(4))
                    if 40000 <= lo <= hi <= 450000 and hi <= lo * 2.5:
                        salary_sample_hits += 1
                        if len(salary_kwic_samples) < 12:
                            salary_kwic_samples.append((f"${lo:,}-${hi:,}", re.sub(r'\s+', ' ', snippet).strip()))
                        break
                elif m2:
                    lo, hi = int(m2.group(1))*1000, int(m2.group(2))*1000
                    if 40000 <= lo <= hi <= 450000 and hi <= lo * 2.5:
                        salary_sample_hits += 1
                        if len(salary_kwic_samples) < 12:
                            salary_kwic_samples.append((f"${lo:,}-${hi:,}", re.sub(r'\s+', ' ', snippet).strip()))
                        break
        if collected_it >= SAMPLE_TARGET:
            break
    if collected_it >= SAMPLE_TARGET:
        break

print(f"抽樣完成！掃描 {scanned_rows:,} 筆即收集滿 {collected_it:,} 筆 IT 招募長文，耗時 {time.time()-t0:.1f} 秒。\n")

print("[證照正則長文實測命中數與原文上下文抽檢 (每類印出最多 2 條實際命中片段供誤報檢核)]:")
for col in sorted(cert_patterns.keys(), key=lambda k: cert_sample_hits[k], reverse=True):
    hits = cert_sample_hits[col]
    print(f"  - {col:22s} (抽樣命中 {hits:4d} 筆 / {hits/collected_it*100:5.2f}%)")
    for sn in cert_kwic_samples[col]:
        print(f"      -> \"...{sn}...\"")

print(f"\n[美國年薪正則實測 (抽樣命中 {salary_sample_hits:,} 筆) 前 12 筆實際原文片段抽檢]:")
for rng, sn in salary_kwic_samples:
    print(f"  - 萃取區間 [{rng:17s}] | 原文: \"{sn}\"")

print(f"\n[完成] Step 3-1 V2 效度稽核報表已儲存至: {REPORT_FILE}")