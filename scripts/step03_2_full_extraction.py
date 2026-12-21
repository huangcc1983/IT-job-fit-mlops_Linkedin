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
REPORT_FILE = os.path.join(BASE_DIR, "step3_2_full_report.txt")
OUTPUT_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")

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
print("開始執行 Step 3-2 (G1-B + G2-B 定案版)：45 項雙軌證照/標準萃取、純技能去重與分層美國年薪解析...\n")

# ==========================================
# 1. 載入 v4 封板母體 (72,700 筆)
# ==========================================
df = pd.read_csv(INPUT_FILE)
total_rows = len(df)
print(f"載入 v4 唯一封板資料集: {total_rows:,} 筆 | 欄位: {list(df.columns)}")

# ==========================================
# 2. 定案版 45 項字典：36 項純個人證照 (cert_*) + 9 項管理框架/標準 (std_*)
# ==========================================
cert_patterns = {
    # --- 專案與敏捷 (6 項) ---
    'cert_PMP': r'\bpmp\b|project management professional',
    'cert_CAPM': r'\bcapm\b',
    'cert_PMI_ACP': r'\bpmi[\s\-]*acp\b|agile certified practitioner',
    'cert_PgMP_PfMP': r'\bpgmp\b|\bpfmp\b',
    'cert_CSM_PSM': r'certified scrum\s*master|professional scrum master|\bpsm\s*[1i]?\b',
    'cert_CSPO': r'\bcspo\b|certified scrum product owner',
    # --- 資安、稽核與隱私 (13 項) ---
    'cert_CISSP': r'\bcissp\b',
    'cert_CISM': r'\bcism\b',
    'cert_CISA': r'\bcisa\b',
    'cert_CompTIA_SecPlus': r'security\+(?!\w)|security plus|\bsec\+(?!\w)',
    'cert_CompTIA_CySAPlus': r'\bcysa\+(?!\w)|\bcysa\b',
    'cert_CompTIA_CASPPlus': r'\bcasp\+(?!\w)|\bcasp\b|comptia advanced security practitioner',
    'cert_SSCP': r'\bsscp\b',
    'cert_CEH': r'\bceh\b|certified ethical hacker',
    'cert_CCSP': r'\bccsp\b',
    'cert_OSCP': r'\boscp\b',
    'cert_CRISC': r'\bcrisc\b',
    'cert_GIAC_GSEC': r'\bgiac\b|\bgsec\b|\bgcih\b|\bgpen\b',
    'cert_CIPP_CIPM_CIPT': r'\bcipp(?:/[a-z]+)?\b|\bcipm\b|\bcipt\b',
    # --- 雲端、網路、基礎架構與作業系統 (14 項) ---
    'cert_AWS': r'aws certified|aws[\s\-]+(?:solutions architect|developer|sysops|devops|cloud practitioner)|aws certification',
    'cert_Azure': (
        r'azure certified|microsoft certified[:\s\-]+azure|'
        r'\baz-(?:900|104|204|305|400|500)\b|'
        r'azure[\s\-]+(?:solutions architect|administrator|fundamentals)|'
        r'azure[\s\-]+(?:developer|devops engineer|security engineer|data engineer|ai engineer)[\s\-]+(?:associate|expert|certif)'
    ),
    'cert_GCP': (
        r'google cloud certified|gcp certified|'
        r'google[\s\-]+(?:professional cloud architect|associate cloud engineer|professional data engineer|professional cloud security|professional cloud devops|cloud digital leader)'
    ),
    'cert_CCNA': r'\bccna\b',
    'cert_CCNP': r'\bccnp\b',
    'cert_CCIE': r'\bccie\b',
    'cert_MCSE_MCSA': r'\bmcse\b|\bmcsa\b',
    'cert_CompTIA_NetPlus': r'network\+(?!\w)|network plus|\bnet\+(?!\w)',
    'cert_CompTIA_APlus': r'comptia a\+(?!\w)|(?<!\w)a\+\s*cert',
    'cert_CompTIA_CloudPlus': r'cloud\+(?!\w)|comptia cloud\+?(?!\w)',
    'cert_CompTIA_LinuxPlus': r'linux\+(?!\w)|comptia linux\+?(?!\w)',
    'cert_CKA_K8s': r'\bcka\b|\bckad\b|\bcks\b|certified kubernetes',
    'cert_VMware_VCP': r'\bvcp\b|vmware certified',
    'cert_RHCE_RHCSA': r'\brhce\b|\brhcsa\b',
    # --- 數據、BI 與企業系統 (3 項) ---
    'cert_Data_BI': (
        r'databricks certified|snowpro|snowflake[\s\-]+(?:certified|certification)|'
        r'tableau[\s\-]+(?:certified|desktop specialist|server certified)|'
        r'power\s*bi[\s\-]+(?:certified|certification)|'
        r'microsoft certified[:\s\-]+(?:data analyst|power bi|azure data)|'
        r'\b(?:pl-300|dp-100|dp-203|dp-900|da-100)\b'
    ),
    'cert_Salesforce': r'salesforce certified',
    'cert_SAP': r'sap certified',
}

std_patterns = {
    # --- 9 項管理框架與合規標準 (含 G2-B 納管之 NIST) ---
    'std_ITIL': r'\bitil\b',
    'std_NIST': r'\bnist\b',
    'std_Six_Sigma': r'six sigma|lean six sigma|green belt|black belt',
    'std_ISO_27001': r'iso[\s/\-]*iec[\s\-]*27001|iso[\s\-]*27001',
    'std_ISO_42001': r'iso[\s/\-]*iec[\s\-]*42001|iso[\s\-]*42001',
    'std_SAFe': r'scaled agile framework|\bsafe\s+(?:agilist|scrum|popm|cert|agile|methodology|framework|4|5|6)',
    'std_TOGAF': r'\btogaf\b',
    'std_PRINCE2': r'\bprince\s*2\b',
    'std_COBIT': r'\bcobit\b',
}

cert_cols = list(cert_patterns.keys())
std_cols = list(std_patterns.keys())
all_45_cols = cert_cols + std_cols
all_patterns = {**cert_patterns, **std_patterns}

compiled_all = {k: re.compile(v, re.IGNORECASE) for k, v in all_patterns.items()}
safe_case_sensitive = re.compile(r'\bSAFe\b')  # 區分大小寫捕獲 SAFe，避免誤抓一般英文 safe

# ==========================================
# 3. 計算 job_skills 單軌基準捕獲 & 產出反向去重純技能欄 job_skills_pure
# ==========================================
skills_raw_series = df['job_skills'].fillna('').astype(str)
skills_lower_series = skills_raw_series.str.lower()

baseline_hits = {}
for col in all_45_cols:
    pat = all_patterns[col]
    if col == 'cert_CSM_PSM':
        # 結構化技能標籤中安全補抓獨立標籤 csm
        mask = skills_lower_series.str.contains(pat + r'|(?:^|,)\s*csm\s*(?:,|$)', regex=True, na=False)
    elif col == 'std_SAFe':
        # 支援區分大小寫 \bSAFe\b 或完整片語，杜絕誤抓 safe work environment
        mask = (
            skills_raw_series.str.contains(r'\bSAFe\b', regex=True, case=True, na=False) |
            skills_lower_series.str.contains(pat, regex=True, na=False)
        )
    else:
        mask = skills_lower_series.str.contains(pat, regex=True, na=False)
    df[col] = mask.astype(np.int8)
    baseline_hits[col] = int(mask.sum())

base_any_cert = int((df[cert_cols].sum(axis=1) > 0).sum())
base_any_std = int((df[std_cols].sum(axis=1) > 0).sum())
base_any_all = int((df[all_45_cols].sum(axis=1) > 0).sum())

# 建立 job_skills_pure：同義詞正規化 + 剔除學歷/泛稱雜詞 + 剝離 45 項證照/標準重複詞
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
    'aws tools and services': 'aws',
    'aws services': 'aws',
    'aws cloud': 'aws',
    'microsoft azure': 'azure',
    'azure cloud': 'azure',
    'azure ad': 'azure active directory',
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
    'microsoft power bi': 'power bi',
    'js': 'javascript',
    'ts': 'typescript',
    'data analytics': 'data analysis',
    'microsoft office suite': 'microsoft office',
    'microsoft suite': 'microsoft office',
    'microsoft office 365': 'microsoft 365',
}

SPLIT_MAP = {
    'agile scrum': ['agile', 'scrum'],
    'agile/scrum': ['agile', 'scrum'],
    'scrum/agile': ['agile', 'scrum'],
}

NON_SKILL_NOISE = {
    "bachelor's degree", "bachelors degree", "master's degree", "masters degree",
    "associate's degree", "high school diploma", "phd", "doctorate",
    "certification", "certifications", "microsoft certifications", "professional certifications",
}

combined_strip_regex = re.compile('|'.join(all_patterns.values()), re.IGNORECASE)

def build_pure_skills(raw_str):
    if not raw_str:
        return ""
    pure_tokens = []
    seen = set()
    for part in raw_str.split(','):
        raw_part = part.strip()
        if not raw_part:
            continue
        # 若原詞精確為 SAFe 縮寫直接剝離
        if raw_part == 'SAFe':
            continue
        t = re.sub(r'\s+', ' ', raw_part.lower())
        if not t or t in NON_SKILL_NOISE or t == 'csm':
            continue
        expanded = SPLIT_MAP.get(t, [SYNONYM_MAP.get(t, t)])
        for sub_t in expanded:
            sub_t = SYNONYM_MAP.get(sub_t, sub_t)
            if not sub_t or sub_t in NON_SKILL_NOISE or sub_t == 'csm':
                continue
            if combined_strip_regex.search(sub_t):
                continue
            if sub_t not in seen:
                seen.add(sub_t)
                pure_tokens.append(sub_t)
    return ", ".join(pure_tokens)

df['job_skills_pure'] = skills_raw_series.apply(build_pure_skills)

pure_vocab_counter = Counter()
for s in df['job_skills_pure']:
    if s:
        pure_vocab_counter.update(s.split(', '))

print("\n=== 1. 純技能欄位 job_skills_pure 建構與詞頻分佈摘要 ===")
print(f"純技能不重複詞彙總數: {len(pure_vocab_counter):,} 種")
for mf in [100, 300, 500, 1000]:
    print(f"  出現 >= {mf:4d} 筆之純技能數: {sum(1 for _, v in pure_vocab_counter.items() if v >= mf):,} 種")
print("[Top 15 純技能檢核 (確認已排除學歷雜詞與重複證照詞，且保留核心技術與產業法規)]:")
for rank, (sk, cnt) in enumerate(pure_vocab_counter.most_common(15), 1):
    print(f"  {rank:2d}. {sk:28s} : {cnt:6,} 筆 ({cnt/total_rows*100:5.2f}%)")

# 確認 G2-B 留存於純技能之 5 項產業法規均無誤刪
print("[G2-B 產業法規留存檢核於 job_skills_pure]:",
      {reg: pure_vocab_counter.get(reg, 0) for reg in ['hipaa', 'pci-dss', 'gdpr', 'soc 2', 'fedramp']})

# ==========================================
# 4. 單趟全量分塊掃描 5GB job_summary.csv
# ==========================================
target_links = set(df['job_link'])
us_links = set(df.loc[df['search_country'] == 'United States', 'job_link'])

sal_context_pat = re.compile(r'(?:salary|compensation|pay|base|annual|range|earning).{0,65}', re.IGNORECASE)
sal_range_pat = re.compile(r'\$\s*([4-9]\d|[1-4]\d\d),(\d{3})(?:\.\d{2})?\s*(?:-|–|—|to)\s*\$?\s*([4-9]\d|[1-4]\d\d),(\d{3})', re.IGNORECASE)
sal_k_pat = re.compile(r'\$\s*([4-9]\d|[1-4]\d\d)\s*k\s*(?:-|–|—|to)\s*\$?\s*([4-9]\d|[1-4]\d\d)\s*k\b', re.IGNORECASE)

def extract_us_salary_tuple(text_str):
    for ctx in sal_context_pat.finditer(text_str):
        snippet = ctx.group(0)
        m1 = sal_range_pat.search(snippet)
        if m1:
            lo = int(m1.group(1) + m1.group(2))
            hi = int(m1.group(3) + m1.group(4))
            if 40000 <= lo <= hi <= 450000 and hi <= lo * 2.5:
                return (lo, hi, (lo + hi) / 2.0)
        m2 = sal_k_pat.search(snippet)
        if m2:
            lo = int(m2.group(1)) * 1000
            hi = int(m2.group(2)) * 1000
            if 40000 <= lo <= hi <= 450000 and hi <= lo * 2.5:
                return (lo, hi, (lo + hi) / 2.0)
    return None

def get_kwic(text, match, window=45):
    s = max(0, match.start() - window)
    e = min(len(text), match.end() + window)
    return re.sub(r'\s+', ' ', text[s:e]).strip()

# 針對所有 14 項新增規則 + 3 項前次修補規則進行 KWIC 實文抽檢
audit_targets = {
    'cert_MCSE_MCSA', 'cert_CompTIA_CySAPlus', 'cert_CCIE', 'cert_CompTIA_CASPPlus',
    'cert_SSCP', 'cert_CIPP_CIPM_CIPT', 'cert_CompTIA_CloudPlus', 'cert_PMI_ACP',
    'cert_PgMP_PfMP', 'cert_CompTIA_LinuxPlus', 'cert_CSPO',
    'std_TOGAF', 'std_COBIT', 'std_NIST',
    'std_SAFe', 'cert_Data_BI', 'cert_Azure', 'cert_GCP'
}
verify_kwic = defaultdict(list)

summary_hits = {}
summary_salaries = {}
matched_summaries = 0
total_scanned = 0

print("\n=== 2. 開始全量分塊串流掃描 5GB job_summary.csv (每 20 萬筆回報進度) ===")
chunk_iter = pd.read_csv(SUMMARY_FILE, usecols=['job_link', 'job_summary'], chunksize=50000)

for idx, chunk in enumerate(chunk_iter, 1):
    total_scanned += len(chunk)
    sub = chunk[chunk['job_link'].isin(target_links)]
    if not sub.empty:
        matched_summaries += len(sub)
        for link, raw_text in zip(sub['job_link'], sub['job_summary'].fillna('')):
            txt = str(raw_text)
            found = []
            for col, creg in compiled_all.items():
                m = creg.search(txt)
                if not m and col == 'std_SAFe':
                    m = safe_case_sensitive.search(txt)
                if m:
                    found.append(col)
                    if col in audit_targets and len(verify_kwic[col]) < 2:
                        verify_kwic[col].append(get_kwic(txt, m))
            if found:
                summary_hits[link] = found
            if link in us_links and '$' in txt:
                sal_res = extract_us_salary_tuple(txt)
                if sal_res is not None:
                    summary_salaries[link] = sal_res
    if idx % 4 == 0:
        elapsed = time.time() - t0
        sys.stdout.terminal.write(
            f"  [進度] 已掃描 {total_scanned:,} 筆 | 命中 IT 長文 {matched_summaries:,} 筆 | "
            f"已萃取年薪 {len(summary_salaries):,} 筆 | 耗時 {elapsed:.1f}s\n"
        )
        sys.stdout.terminal.flush()

print(f"5GB 全量掃描完成！共掃描 {total_scanned:,} 筆，成功比對 IT 招募長文 {matched_summaries:,} 筆 (覆蓋率 {matched_summaries/total_rows*100:.2f}%)，總耗時 {time.time()-t0:.1f} 秒。")

# 合併雙軌結果 (job_skills OR job_summary)
link_to_idx = pd.Series(df.index.values, index=df['job_link']).to_dict()
for link, hit_cols in summary_hits.items():
    row_i = link_to_idx.get(link)
    if row_i is not None:
        for col in hit_cols:
            df.at[row_i, col] = 1

# 寫入彙總指標 (嚴格區分純個人證照 vs. 管理框架/標準)
df['cert_count'] = df[cert_cols].sum(axis=1).astype(np.int8)
df['has_any_cert'] = (df['cert_count'] > 0).astype(np.int8)
df['std_count'] = df[std_cols].sum(axis=1).astype(np.int8)
df['has_any_std'] = (df['std_count'] > 0).astype(np.int8)
df['has_any_cert_or_std'] = ((df['cert_count'] + df['std_count']) > 0).astype(np.int8)

# 寫入美國年薪欄位
df['salary_min_usd'] = df['job_link'].map(lambda x: summary_salaries[x][0] if x in summary_salaries else np.nan)
df['salary_max_usd'] = df['job_link'].map(lambda x: summary_salaries[x][1] if x in summary_salaries else np.nan)
df['salary_usd_est'] = df['job_link'].map(lambda x: summary_salaries[x][2] if x in summary_salaries else np.nan)

# ==========================================
# 5. 雙口徑增益對比表 (36 項純個人證照 vs. 9 項管理框架/標準)
# ==========================================
after_any_cert = int(df['has_any_cert'].sum())
after_any_std = int(df['has_any_std'].sum())
after_any_all = int(df['has_any_cert_or_std'].sum())

print("\n=== 3. 雙口徑雙軌萃取整體增益對比 (job_skills 單軌 vs. 合併 5GB 長文) ===")
print(f"[口徑 1：36 項純個人證照]  {base_any_cert:,} 筆 ({base_any_cert/total_rows*100:.2f}%) -> {after_any_cert:,} 筆 ({after_any_cert/total_rows*100:.2f}%) | 增益 {after_any_cert/base_any_cert:.2f}x")
print(f"[口徑 2： 9 項框架與標準]  {base_any_std:,} 筆 ({base_any_std/total_rows*100:.2f}%) -> {after_any_std:,} 筆 ({after_any_std/total_rows*100:.2f}%) | 增益 {after_any_std/base_any_std:.2f}x")
print(f"[合併總計：45 項任一命中]  {base_any_all:,} 筆 ({base_any_all/total_rows*100:.2f}%) -> {after_any_all:,} 筆 ({after_any_all/total_rows*100:.2f}%) | 增益 {after_any_all/base_any_all:.2f}x")

def print_group_table(title, cols_subset):
    rows = []
    for col in cols_subset:
        b = baseline_hits[col]
        a = int(df[col].sum())
        gain = round(a / b, 2) if b > 0 else 'N/A'
        rows.append({
            '特徵欄位': col,
            '僅Skills': b,
            '合併長文後': a,
            '佔母體(%)': round(a / total_rows * 100, 2),
            '增益倍率': gain
        })
    print(f"\n--- {title} ---")
    print(pd.DataFrame(rows).sort_values('合併長文後', ascending=False).to_string(index=False))

print_group_table("36 項純個人執業證照 (cert_*) 雙軌捕獲明細", cert_cols)
print_group_table("9 項管理框架與合規標準 (std_*) 雙軌捕獲明細", std_cols)

print("\n=== 4. 各職務家族「純個人證照 vs. 管理框架/標準」滲透率對照 (%) ===")
fam_pen = df.groupby('job_family').agg(
    總筆數=('job_link', 'count'),
    純個人證照比例=('has_any_cert', lambda x: round(x.mean() * 100, 2)),
    框架標準比例=('has_any_std', lambda x: round(x.mean() * 100, 2)),
    任一命中比例=('has_any_cert_or_std', lambda x: round(x.mean() * 100, 2))
).sort_values('純個人證照比例', ascending=False)
print(fam_pen.to_string())

# ==========================================
# 6. 美國境內年薪 EDA 摘要 (含職級分層檢核，控管年資混淆變數)
# ==========================================
print("\n=== 5. 美國境內 IT 職缺年薪 EDA 摘要 (USD) ===")
us_df = df[df['search_country'] == 'United States'].copy()
us_sal = us_df.dropna(subset=['salary_usd_est']).copy()
print(f"美國 IT 靶區總數: {len(us_df):,} 筆 | 成功萃取有效年薪: {len(us_sal):,} 筆 (萃取率 {len(us_sal)/len(us_df)*100:.2f}%)")

if len(us_sal) > 0:
    sal_by_fam = us_sal.groupby('job_family')['salary_usd_est'].agg(
        有效筆數='count',
        P25=lambda x: np.percentile(x, 25),
        中位數='median',
        平均數='mean',
        P75=lambda x: np.percentile(x, 75)
    ).round(0).sort_values('中位數', ascending=False)
    print("\n[各職務家族美國年薪分佈 (USD)]:")
    print(sal_by_fam.to_string())

    # 切分 4 組互斥條件，並依 job_level 分層對照 (防止把資深年資誤判為證照溢價)
    cond_sal_grp = [
        (us_sal['has_any_cert'] == 1) & (us_sal['has_any_std'] == 1),
        (us_sal['has_any_cert'] == 1) & (us_sal['has_any_std'] == 0),
        (us_sal['has_any_cert'] == 0) & (us_sal['has_any_std'] == 1),
    ]
    us_sal['cert_std_group'] = np.select(
        cond_sal_grp,
        ['3_同時含個人證照與框架標準', '2_僅含純個人證照', '1_僅含框架/標準'],
        default='0_無目標證照與框架要求'
    )
    print("\n[依職級 (job_level) 分層對照：純個人證照 vs. 框架標準之美國年薪 (USD)]:")
    strat_sal = us_sal.groupby(['job_level', 'cert_std_group'])['salary_usd_est'].agg(
        有效筆數='count',
        中位數='median',
        平均數='mean'
    ).round(0)
    print(strat_sal.to_string())

# ==========================================
# 7. 新增與修補規則之長文 KWIC 事後效度抽檢
# ==========================================
print("\n=== 6. 新增 14 項與修補 4 項規則之 5GB 長文 KWIC 效度抽檢 (每項最多 2 條原文) ===")
for col in sorted(audit_targets):
    snippets = verify_kwic[col]
    print(f"  - {col:24s} (抽檢顯示 {len(snippets)} 條 / 全量雙軌命中 {int(df[col].sum()):,} 筆)")
    for sn in snippets:
        print(f"      -> \"...{sn}...\"")

# 匯出 Step 3 最終強化特徵資料集
df.to_csv(OUTPUT_FILE, index=False)
print(f"\n[完成] Step 3 強化特徵資料集已匯出至: {OUTPUT_FILE}")
print(f"[完成] 總筆數: {len(df):,} 筆 | 總欄位數: {len(df.columns)} 欄")
print(f"[完成] 報表已儲存至: {REPORT_FILE}")