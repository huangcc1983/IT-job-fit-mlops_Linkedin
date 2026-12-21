import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENRICHED_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SPLIT_MAP_FILE = os.path.join(BASE_DIR, "step4_split_map.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step6b_diagnostic_cert_ablation_report.txt")

MIN_DF_LOCKED = 100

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

def split_skills(text):
    if not text:
        return []
    return [t.strip() for t in text.split(',') if t.strip()]

def build_pre(use_skills, extra_cols):
    transformers = []
    if extra_cols:
        transformers.append(('certs_stds', 'passthrough', extra_cols))
    if use_skills:
        transformers.append(('skills', TfidfVectorizer(
            tokenizer=split_skills, token_pattern=None, lowercase=False,
            min_df=MIN_DF_LOCKED, sublinear_tf=True
        ), 'job_skills_pure'))
    return ColumnTransformer(transformers)

if __name__ == "__main__":
    sys.stdout = Logger(REPORT_FILE)
    t0 = time.time()
    print("開始執行 Step 6b (唯讀補充)：證照/框架優先消融實驗 + 非典型高權重詞彙診斷查詢...\n")

    df = pd.read_csv(ENRICHED_FILE)
    split_df = pd.read_csv(SPLIT_MAP_FILE)
    df = df.merge(split_df, on='job_link', how='inner')

    df_train = df[df['split'] == 'train'].copy().reset_index(drop=True)
    df_train['job_skills_pure'] = df_train['job_skills_pure'].fillna('')

    cert_cols = [c for c in df_train.columns if c.startswith('cert_') and c != 'cert_count']
    std_cols = [c for c in df_train.columns if c.startswith('std_') and c != 'std_count']
    all_45_cols = cert_cols + std_cols
    active_45_cols = [c for c in all_45_cols if df_train[c].nunique() > 1]

    y_train = df_train['job_family']
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        'f1_macro': 'f1_macro',
        'f1_weighted': 'f1_weighted',
        'accuracy': 'accuracy',
        'neg_log_loss': 'neg_log_loss'
    }

    # ==========================================
    # 1. 順向消融實驗：僅證照/框架 -> 證照/框架 + 純技能 (與 Step 7 基準完全對齊)
    # ==========================================
    print("=== 1. 順向消融實驗 (5-Fold CV, 訓練集 58,160 筆, LogisticRegression C=1.0 balanced) ===")
    configs = [
        ("A0_僅純證照/框架 (44項可用特徵)", False, active_45_cols, active_45_cols),
        ("A1_僅純技能 (1,554項特徵)", True, [], ['job_skills_pure']),
        ("A2_證照/框架 + 純技能 (1,598維全特徵)", True, active_45_cols, ['job_skills_pure'] + active_45_cols),
    ]

    rows = []
    for label, use_sk, ex_cols, x_cols in configs:
        pipe = Pipeline([
            ('pre', build_pre(use_sk, ex_cols)),
            ('clf', LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42))
        ])
        cv_out = cross_validate(pipe, df_train[x_cols], y_train, cv=skf, scoring=scoring, n_jobs=-1)
        rows.append({
            '消融組別': label,
            'Macro_F1': round(cv_out['test_f1_macro'].mean(), 4),
            'Macro_F1_SD': round(cv_out['test_f1_macro'].std(), 4),
            'Weighted_F1': round(cv_out['test_f1_weighted'].mean(), 4),
            'Accuracy': round(cv_out['test_accuracy'].mean(), 4),
            'Log_Loss': round(-cv_out['test_neg_log_loss'].mean(), 4)
        })

    df_res = pd.DataFrame(rows)
    print(df_res.to_string(index=False))

    f1_a0 = df_res.loc[0, 'Macro_F1']
    f1_a2 = df_res.loc[2, 'Macro_F1']
    print(f"\n[報告可直接引用句型]: Step 7 消融實驗顯示，僅用純證照／框架 Macro_F1 為 {f1_a0:.4f}，加上技能後升至 {f1_a2:.4f} (淨提升 +{f1_a2 - f1_a0:.4f})。")

    # ==========================================
    # 2. 非典型 / 跨領域高權重詞彙診斷查詢 (訓練集分布與實例抽檢)
    # ==========================================
    print("\n=== 2. 非典型 / 跨領域高權重詞彙診斷查詢 (訓練集 58,160 筆) ===")
    df_train['_skill_set'] = df_train['job_skills_pure'].apply(lambda s: set(split_skills(s)))

    probe_terms = [
        ('cash handling', '5_軟體工程與開發 (Software Dev)'),
        ('cnc programming', '5_軟體工程與開發 (Software Dev)'),
        ('retail experience', '5_軟體工程與開發 (Software Dev)'),
        ('business analysis', '6_IT支援與系統維運 (IT Support/Ops)'),
        ('business analyst', '6_IT支援與系統維運 (IT Support/Ops)')
    ]

    meta_cols = [c for c in ['job_title', 'company', 'search_country', 'job_level'] if c in df_train.columns]

    for term, target_fam in probe_terms:
        mask = df_train['_skill_set'].apply(lambda st: term in st)
        sub = df_train[mask]
        n_total = len(sub)
        n_target = int((sub['job_family'] == target_fam).sum())
        pct_target = (n_target / n_total * 100) if n_total > 0 else 0.0
        top_dist = sub['job_family'].value_counts().head(3).to_dict()

        print(f"\n--- 檢核技能: '{term}' (目標觀察職類: {target_fam}) ---")
        print(f"訓練集總出現筆數: {n_total} 筆 | 歸屬目標職類: {n_target} 筆 ({pct_target:.1f}%) | 前三大職類分佈: {top_dist}")

        sample_sub = sub[sub['job_family'] == target_fam].head(5)
        for idx_r, r in sample_sub.iterrows():
            meta_str = " | ".join([f"{c}={r[c]}" for c in meta_cols if pd.notna(r[c])])
            sk_preview = r['job_skills_pure'][:120] + ("..." if len(r['job_skills_pure']) > 120 else "")
            print(f"  [樣本] {meta_str} | skills: {sk_preview}")

    print(f"\n[完成] Step 6b 耗時 {time.time()-t0:.1f} 秒，報表已儲存至: {REPORT_FILE}")