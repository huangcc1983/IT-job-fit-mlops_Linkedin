import os
import sys
import re
import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SUMMARY_FILE = os.path.join(BASE_DIR, "job_summary.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step3_3_exp_pilot_report.txt")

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

def safe_spearman(s1, s2):
    s1 = pd.Series(s1).reset_index(drop=True)
    s2 = pd.Series(s2).reset_index(drop=True)
    valid = s1.notna() & s2.notna()
    s1, s2 = s1[valid], s2[valid]
    if len(s1) < 3 or s1.nunique() < 2 or s2.nunique() < 2:
        return np.nan
    return float(s1.rank().corr(s2.rank(), method='pearson'))

if __name__ == "__main__":
    sys.stdout = Logger(REPORT_FILE)
    t0 = time.time()
    print("開始執行 Step 3-3 (年資探索快篩 Pilot)：僅針對美國有效年薪子集 (7,635 筆) 測試年資萃取與薪資關聯...\n")

    df = pd.read_csv(
        INPUT_FILE,
        usecols=['job_link', 'job_family', 'job_level', 'search_country',
                 'salary_usd_est', 'has_any_cert', 'has_any_std', 'has_any_cert_or_std']
    )
    us_sal = df[(df['search_country'] == 'United States') & (df['salary_usd_est'].notna())].copy().reset_index(drop=True)
    target_links = set(us_sal['job_link'])
    print(f"載入美國有效年薪樣本: {len(us_sal):,} 筆")

    exp_pat = re.compile(
        r'(?:(?:minimum(?:\s+of)?|at\s+least|requires?|requiring)\s+)?'
        r'(\d{1,2})\s*(?:\+|plus|\s*(?:-|–|—|to)\s*\d{1,2})?\s*'
        r'years?(?:\s*\(\d{1,2}\))?\s+(?:of\s+)?'
        r'(?:[\w\-/]+\s+){0,3}?experience\b',
        re.IGNORECASE
    )

    def get_kwic(text, match, window=40):
        s = max(0, match.start() - window)
        e = min(len(text), match.end() + window)
        return re.sub(r'\s+', ' ', text[s:e]).strip()

    exp_max_map = {}
    exp_match_cnt_map = {}
    kwic_samples = []

    scanned = 0
    matched_rows = 0

    print("\n=== 1. 開始串流掃描 5GB job_summary.csv (僅對 7,635 筆目標執行正則) ===")
    for idx, chunk in enumerate(pd.read_csv(SUMMARY_FILE, usecols=['job_link', 'job_summary'], chunksize=50000), 1):
        scanned += len(chunk)
        sub = chunk[chunk['job_link'].isin(target_links)]
        if not sub.empty:
            matched_rows += len(sub)
            for link, raw_txt in zip(sub['job_link'], sub['job_summary'].fillna('')):
                txt = str(raw_txt)
                yrs = []
                first_m = None
                for m in exp_pat.finditer(txt):
                    y = int(m.group(1))
                    if 0 <= y <= 20:
                        yrs.append(y)
                        if first_m is None:
                            first_m = m
                if yrs:
                    exp_max_map[link] = max(yrs)
                    exp_match_cnt_map[link] = len(yrs)
                    if len(kwic_samples) < 15:
                        kwic_samples.append((max(yrs), len(yrs), get_kwic(txt, first_m)))
        if idx % 6 == 0:
            sys.stdout.terminal.write(
                f"  [進度] 已掃描 {scanned:,} 筆 | 命中目標長文 {matched_rows:,}/{len(target_links):,} | "
                f"成功萃取年資 {len(exp_max_map):,} 筆 ({time.time()-t0:.1f}s)\n"
            )
            sys.stdout.terminal.flush()
        if matched_rows >= len(target_links):
            break

    print(f"掃描完成！共掃描 {scanned:,} 筆，比對目標 {matched_rows:,} 筆，總耗時 {time.time()-t0:.1f} 秒。")

    us_sal['exp_years'] = us_sal['job_link'].map(exp_max_map)
    us_sal['exp_mentions'] = us_sal['job_link'].map(exp_match_cnt_map).fillna(0).astype(int)

    valid_exp = us_sal.dropna(subset=['exp_years']).copy()
    ext_rate = len(valid_exp) / len(us_sal) * 100
    multi_rate = (valid_exp['exp_mentions'] >= 2).mean() * 100 if len(valid_exp) > 0 else 0

    print("\n=== 2. 年資萃取覆蓋率與基本分佈 ===")
    print(f"成功萃取年資筆數: {len(valid_exp):,} / {len(us_sal):,} 筆 (萃取率 {ext_rate:.2f}%)")
    print(f"單篇長文出現 >= 2 組年資描述比例: {multi_rate:.2f}%")
    print(f"要求年資分佈: 平均 {valid_exp['exp_years'].mean():.2f} 年 | 中位數 {valid_exp['exp_years'].median():.1f} 年 | "
          f"P25: {valid_exp['exp_years'].quantile(0.25):.1f} | P75: {valid_exp['exp_years'].quantile(0.75):.1f}")

    print("\n=== 3. 構念效度檢核：職級 (job_level) vs. 萃取年資 ===")
    print(valid_exp.groupby('job_level')['exp_years'].agg(['count', 'median', 'mean']).round(2).to_string())

    bins = [-1, 2, 5, 8, 11, 20]
    labels = ['1_0~2年', '2_3~5年', '3_6~8年', '4_9~11年', '5_12年以上']
    valid_exp['exp_bucket'] = pd.cut(valid_exp['exp_years'], bins=bins, labels=labels)

    r_all = safe_spearman(valid_exp['exp_years'], valid_exp['salary_usd_est'])
    print(f"\n=== 4. 年資與美國年薪關聯分析 (全體 Spearman r = {r_all:.4f}) ===")
    bucket_tbl = valid_exp.groupby('exp_bucket', observed=False).agg(
        有效筆數=('salary_usd_est', 'count'),
        年薪中位數=('salary_usd_est', 'median'),
        年薪平均數=('salary_usd_est', 'mean'),
        證照或框架比例=('has_any_cert_or_std', lambda x: round(x.mean() * 100, 2))
    ).round(0)
    print(bucket_tbl.to_string())

    print("\n=== 5. 各職務家族內部：年資中位數與年薪相關性 (Spearman r) ===")
    fam_rows = []
    for fam, grp in valid_exp.groupby('job_family'):
        if len(grp) >= 20:
            r_f = safe_spearman(grp['exp_years'], grp['salary_usd_est'])
            fam_rows.append({
                '職務家族': fam,
                '有效筆數': len(grp),
                '要求年資中位數': grp['exp_years'].median(),
                '年薪中位數(USD)': round(grp['salary_usd_est'].median(), 0),
                'Spearman_r': round(r_f, 4) if pd.notna(r_f) else np.nan
            })
    print(pd.DataFrame(fam_rows).sort_values('Spearman_r', ascending=False).to_string(index=False))

    print("\n=== 6. 年資正則 KWIC 實文抽檢 (前 15 筆實際命中片段) ===")
    for yr, cnt, sn in kwic_samples:
        print(f"  - [取最大值 {yr:2d} 年 | 文中共 {cnt} 處] 原文: \"...{sn}...\"")

    print(f"\n[完成] 年資快篩報表已儲存至: {REPORT_FILE}")