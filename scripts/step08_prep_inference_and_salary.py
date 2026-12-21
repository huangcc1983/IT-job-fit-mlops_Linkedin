import os
import sys
import json
import time
import pandas as pd
import numpy as np
from predictor_engine import JobFamilyPredictor, split_skills

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENRICHED_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SPLIT_MAP_FILE = os.path.join(BASE_DIR, "step4_split_map.csv")
MODEL_PKL_FILE = os.path.join(BASE_DIR, "job_family_classifier_g3a.pkl")
TOP_WEIGHTS_FILE = os.path.join(BASE_DIR, "step6_top_feature_weights.csv")

UI_CATALOG_FILE = os.path.join(BASE_DIR, "step8_ui_catalog.json")
SALARY_STATS_FILE = os.path.join(BASE_DIR, "step8_salary_stats.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step8_prep_report.txt")

# 依 Step 6b 診斷排除的非典型跨領域雜訊詞彙（僅過濾前端展示與推薦，不動原始模型）
NOISY_UI_SKILLS = {
    'cash handling', 'cnc programming', 'retail experience',
    'cashier operations', 'cash control', 'store operations', 'food handling'
}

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

if __name__ == "__main__":
    sys.stdout = Logger(REPORT_FILE)
    t0 = time.time()
    print("開始執行 Step 8 收斂準備：推論引擎冒煙測試 + UI 乾淨字典 + 年薪子集統計彙整...\n")

    # 1. 驗證 predictor_engine 載入 .pkl 與冒煙測試
    engine = JobFamilyPredictor(MODEL_PKL_FILE)
    smoke_res = engine.predict(
        selected_certs_stds=['cert_PMP', 'std_ISO_27001'],
        selected_skills=['python', 'project management', 'information security']
    )
    print(f"[1. 推論封裝冒煙測試成功] 模型={engine.model_name} (C={engine.C}), 可用證照/框架={len(engine.active_45_cols)} 項, 略過全零欄={engine.dropped_zero_cols}")
    print(f"   測試輸入 (PMP + ISO27001 + python/PM/infosec) -> 最高預測: {smoke_res['top_job_family']} ({smoke_res['rankings'][0]['probability']*100:.1f}%)")

    # 2. 建立乾淨前端選項字典 (排除非典型雜訊技能)
    sk_vocab = list(engine.pipeline.named_steps['pre'].named_transformers_['skills'].get_feature_names_out())
    clean_skills = sorted([s for s in sk_vocab if s.lower() not in NOISY_UI_SKILLS])

    df_w = pd.read_csv(TOP_WEIGHTS_FILE)
    clean_top_features = {}
    for jf, grp in df_w.groupby('job_family'):
        valid_items = []
        for _, r in grp.iterrows():
            feat_str = str(r['feature'])
            raw_name = feat_str.split(':', 1)[1] if ':' in feat_str else feat_str
            if raw_name.lower() not in NOISY_UI_SKILLS:
                valid_items.append({'feature': feat_str, 'name': raw_name, 'weight': float(r['weight'])})
        clean_top_features[jf] = valid_items

    catalog = {
        'certs_and_stds_priority': engine.active_45_cols,
        'dropped_zero_cols_notice': engine.dropped_zero_cols,
        'skills_supporting': clean_skills,
        'filtered_noisy_skills': sorted(list(NOISY_UI_SKILLS)),
        'top_features_by_family': clean_top_features
    }
    with open(UI_CATALOG_FILE, 'w', encoding='utf-8') as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    print(f"\n[2. 前端乾淨字典已產出] {UI_CATALOG_FILE} (優先證照/框架: {len(engine.active_45_cols)} 項 | 乾淨技能池: {len(clean_skills)} 項)")

    # 3. 彙整美國有效年薪子集統計表 (納入執行步驟供介面與後續決議使用)
    df = pd.read_csv(ENRICHED_FILE)
    split_df = pd.read_csv(SPLIT_MAP_FILE)
    df = df.merge(split_df, on='job_link', how='inner')

    salary_col = None
    for cand in ['annual_salary_usd', 'salary_annual_usd', 'salary_usd', 'annual_salary']:
        if cand in df.columns:
            salary_col = cand
            break

    if salary_col is not None:
        sub_sal = df[df[salary_col].notna() & (df[salary_col] > 0)].copy()
        if 'search_country' in sub_sal.columns:
            sub_us = sub_sal[sub_sal['search_country'] == 'United States'].copy()
            if len(sub_us) > 0:
                sub_sal = sub_us

        sub_sal['has_cert_or_std'] = ((sub_sal['cert_count'] > 0) | (sub_sal['std_count'] > 0)).map({True: '有證照/框架要求', False: '無證照/框架要求'})

        sal_rows = []
        for jf, grp in sub_sal.groupby('job_family'):
            sal_rows.append({
                'job_family': jf,
                'segment': '全體有效年薪樣本',
                'count': int(len(grp)),
                'p25_usd': round(float(grp[salary_col].quantile(0.25)), 0),
                'median_usd': round(float(grp[salary_col].median()), 0),
                'p75_usd': round(float(grp[salary_col].quantile(0.75)), 0)
            })
            for seg_name, s_grp in grp.groupby('has_cert_or_std'):
                sal_rows.append({
                    'job_family': jf,
                    'segment': seg_name,
                    'count': int(len(s_grp)),
                    'p25_usd': round(float(s_grp[salary_col].quantile(0.25)), 0),
                    'median_usd': round(float(s_grp[salary_col].median()), 0),
                    'p75_usd': round(float(s_grp[salary_col].quantile(0.75)), 0)
                })

        df_sal_stats = pd.DataFrame(sal_rows)
        df_sal_stats.to_csv(SALARY_STATS_FILE, index=False, encoding='utf-8-sig')
        print(f"\n[3. 年薪子集統計表已產出] {SALARY_STATS_FILE} (有效筆數: {len(sub_sal):,} 筆, 欄位: {salary_col})")
        print(df_sal_stats[df_sal_stats['segment'] == '全體有效年薪樣本'].to_string(index=False))
    else:
        print(f"\n[3. 提醒] step3_enriched_it_jobs.csv 未直接包含獨立年薪數值欄，現有欄位為: {list(df.columns)}")

    print(f"\n[完成] Step 8 收斂準備耗時 {time.time()-t0:.1f} 秒，報表已儲存至: {REPORT_FILE}")