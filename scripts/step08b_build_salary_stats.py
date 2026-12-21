import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENRICHED_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SPLIT_MAP_FILE = os.path.join(BASE_DIR, "step4_split_map.csv")
SALARY_STATS_FILE = os.path.join(BASE_DIR, "step8_salary_stats.csv")

df = pd.read_csv(ENRICHED_FILE)
split_df = pd.read_csv(SPLIT_MAP_FILE)
df = df.merge(split_df, on='job_link', how='inner')

sub_sal = df[df['salary_usd_est'].notna() & (df['salary_usd_est'] > 0)].copy()
if 'search_country' in sub_sal.columns:
    sub_us = sub_sal[sub_sal['search_country'] == 'United States'].copy()
    if len(sub_us) > 0:
        sub_sal = sub_us

sub_sal['cert_std_group'] = sub_sal['has_any_cert_or_std'].map({
    1: '含證照/框架要求',
    0: '無證照/框架要求',
    True: '含證照/框架要求',
    False: '無證照/框架要求'
}).fillna('未標註')

rows = []
for jf, grp in sub_sal.groupby('job_family'):
    rows.append({
        'job_family': jf,
        'group': '整體美國有效年薪子集',
        'count': int(len(grp)),
        'p25_usd': round(float(grp['salary_usd_est'].quantile(0.25)), 0),
        'median_usd': round(float(grp['salary_usd_est'].median()), 0),
        'p75_usd': round(float(grp['salary_usd_est'].quantile(0.75)), 0)
    })
    for g_name, g_df in grp.groupby('cert_std_group'):
        rows.append({
            'job_family': jf,
            'group': g_name,
            'count': int(len(g_df)),
            'p25_usd': round(float(g_df['salary_usd_est'].quantile(0.25)), 0),
            'median_usd': round(float(g_df['salary_usd_est'].median()), 0),
            'p75_usd': round(float(g_df['salary_usd_est'].quantile(0.75)), 0)
        })

df_out = pd.DataFrame(rows)
df_out.to_csv(SALARY_STATS_FILE, index=False, encoding='utf-8-sig')
print(f"已產出 {SALARY_STATS_FILE} (共 {len(sub_sal):,} 筆美國有效年薪樣本):")
print(df_out[df_out['group'] == '整體美國有效年薪子集'].to_string(index=False))