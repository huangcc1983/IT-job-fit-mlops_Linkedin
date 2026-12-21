import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, SGDClassifier

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENRICHED_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SPLIT_MAP_FILE = os.path.join(BASE_DIR, "step4_split_map.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step5_selectkbest_models_report.txt")

MIN_DF_LOCKED = 100  # 已鎖定 G3-A: min_df=100 + tfidf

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

def build_pre(all_45_cols):
    vec = TfidfVectorizer(
        tokenizer=split_skills, token_pattern=None, lowercase=False,
        min_df=MIN_DF_LOCKED, sublinear_tf=True
    )
    return ColumnTransformer([
        ('skills', vec, 'job_skills_pure'),
        ('certs_stds', 'passthrough', all_45_cols)
    ])

if __name__ == "__main__":
    sys.stdout = Logger(REPORT_FILE)
    t0 = time.time()
    print(f"開始執行 Step 5～6 (鎖定 G3-A: min_df={MIN_DF_LOCKED}, tfidf)：SelectKBest(chi2) 對照 + 核心模型 5-Fold CV...\n")

    df = pd.read_csv(ENRICHED_FILE)
    split_df = pd.read_csv(SPLIT_MAP_FILE)
    df = df.merge(split_df, on='job_link', how='inner')
    df_train = df[df['split'] == 'train'].copy().reset_index(drop=True)
    df_train['job_skills_pure'] = df_train['job_skills_pure'].fillna('')

    cert_cols = [c for c in df_train.columns if c.startswith('cert_') and c != 'cert_count']
    std_cols = [c for c in df_train.columns if c.startswith('std_') and c != 'std_count']
    all_45_cols = cert_cols + std_cols

    X_train = df_train[['job_skills_pure'] + all_45_cols]
    y_train = df_train['job_family']

    # 取得完整特徵名稱清單以供 SelectKBest 檢視
    pre_probe = build_pre(all_45_cols)
    pre_probe.fit(X_train)
    skill_vocab = pre_probe.named_transformers_['skills'].get_feature_names_out()
    feat_names = np.array([f"sk_{w}" for w in skill_vocab] + all_45_cols)
    n_total_feat = len(feat_names)
    print(f"訓練集筆數: {len(df_train):,} 筆 | G3-A 總特徵數: {n_total_feat:,} 維 (純技能 {len(skill_vocab):,} + 證照/框架 {len(all_45_cols)})")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        'f1_macro': 'f1_macro',
        'f1_weighted': 'f1_weighted',
        'accuracy': 'accuracy',
        'neg_log_loss': 'neg_log_loss'
    }

    # ==========================================
    # 1. SelectKBest(chi2) 對照實驗 (以 LogisticRegression balanced 為基準尺)
    # ==========================================
    print("\n=== 1. SelectKBest(chi2) 特徵篩選對照 (G3-A 基準, 5-Fold CV, LogisticRegression balanced) ===")
    k_candidates = [None, 200, 500, 1000]
    k_rows = []

    for k_val in k_candidates:
        t_run = time.time()
        steps = [('pre', build_pre(all_45_cols))]
        if k_val is not None:
            steps.append(('sel', SelectKBest(score_func=chi2, k=k_val)))
        steps.append(('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)))

        pipe = Pipeline(steps)
        cv_out = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        sec = time.time() - t_run

        label = "全特徵 (無 SelectKBest)" if k_val is None else f"SelectKBest(k={k_val})"
        row = {
            '特徵策略': label,
            '保留維度': n_total_feat if k_val is None else k_val,
            'Macro_F1': round(cv_out['test_f1_macro'].mean(), 4),
            'Macro_F1_SD': round(cv_out['test_f1_macro'].std(), 4),
            'Weighted_F1': round(cv_out['test_f1_weighted'].mean(), 4),
            'Accuracy': round(cv_out['test_accuracy'].mean(), 4),
            'Log_Loss': round(-cv_out['test_neg_log_loss'].mean(), 4),
            '耗時(s)': round(sec, 1)
        }
        k_rows.append(row)
        sys.stdout.terminal.write(
            f"  [SelectKBest 進度] {label:26s} | Macro F1={row['Macro_F1']:.4f} | LogLoss={row['Log_Loss']:.4f} ({sec:.1f}s)\n"
        )
        sys.stdout.terminal.flush()

    df_k = pd.DataFrame(k_rows)
    print("\n[SelectKBest(chi2) 對照總表]:")
    print(df_k.to_string(index=False))

    # 檢視 SelectKBest(k=500) 卡方分數最高前 15 項與被排除之證照/標準欄數
    sel_inspect = Pipeline([('pre', build_pre(all_45_cols)), ('sel', SelectKBest(score_func=chi2, k=500))])
    sel_inspect.fit(X_train, y_train)
    scores = sel_inspect.named_steps['sel'].scores_
    mask_500 = sel_inspect.named_steps['sel'].get_support()
    top15_idx = np.argsort(scores)[::-1][:15]
    kept_45 = [c for c, m in zip(all_45_cols, mask_500[len(skill_vocab):]) if m]
    dropped_45 = [c for c, m in zip(all_45_cols, mask_500[len(skill_vocab):]) if not m]

    print("\n[SelectKBest 卡方分數 Top 15 特徵]:")
    for rank, idx_f in enumerate(top15_idx, 1):
        print(f"  {rank:2d}. {feat_names[idx_f]:30s} | chi2={scores[idx_f]:10.1f}")
    print(f"\n[k=500 證照/框架保留情形]: 保留 {len(kept_45)}/{len(all_45_cols)} 項 | 排除 {len(dropped_45)} 項 -> {dropped_45}")

    # ==========================================
    # 2. 核心模型於 G3-A 基準下之 5-Fold 橫向對照 (全特徵 vs. 最佳 k)
    # ==========================================
    best_k_row = df_k[df_k['特徵策略'] != "全特徵 (無 SelectKBest)"].sort_values('Macro_F1', ascending=False).iloc[0]
    best_k_val = int(str(best_k_row['特徵策略']).split('=')[1].rstrip(')'))
    base_lr_f1 = df_k[df_k['特徵策略'] == "全特徵 (無 SelectKBest)"].iloc[0]['Macro_F1']
    use_best_k = best_k_row['Macro_F1'] >= base_lr_f1
    chosen_k = best_k_val if use_best_k else None
    chosen_label = f"SelectKBest(k={chosen_k})" if chosen_k is not None else "全特徵 (無 SelectKBest)"

    print(f"\n=== 2. 核心模型於 G3-A 橫向對照 (採用特徵策略: {chosen_label}) ===")
    core_models = {
        'LinearSVC + Calibrated': CalibratedClassifierCV(
            LinearSVC(class_weight='balanced', dual='auto', max_iter=2000, random_state=42),
            cv=3, method='sigmoid'
        ),
        'LogisticRegression': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=42
        ),
        'SGDClassifier_LogLoss': SGDClassifier(
            loss='log_loss', class_weight='balanced', max_iter=1000, random_state=42
        ),
        'ComplementNB (Baseline)': ComplementNB(alpha=1.0),
    }

    m_rows = []
    for m_name, clf in core_models.items():
        t_run = time.time()
        steps = [('pre', build_pre(all_45_cols))]
        if chosen_k is not None:
            steps.append(('sel', SelectKBest(score_func=chi2, k=chosen_k)))
        steps.append(('clf', clf))

        pipe = Pipeline(steps)
        cv_out = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        sec = time.time() - t_run
        row = {
            '模型名稱': m_name,
            '特徵策略': chosen_label,
            'Macro_F1': round(cv_out['test_f1_macro'].mean(), 4),
            'Macro_F1_SD': round(cv_out['test_f1_macro'].std(), 4),
            'Weighted_F1': round(cv_out['test_f1_weighted'].mean(), 4),
            'Accuracy': round(cv_out['test_accuracy'].mean(), 4),
            'Log_Loss': round(-cv_out['test_neg_log_loss'].mean(), 4),
            '耗時(s)': round(sec, 1)
        }
        m_rows.append(row)
        sys.stdout.terminal.write(
            f"  [核心模型進度] {m_name:25s} | Macro F1={row['Macro_F1']:.4f} | LogLoss={row['Log_Loss']:.4f} ({sec:.1f}s)\n"
        )
        sys.stdout.terminal.flush()

    df_m = pd.DataFrame(m_rows).sort_values('Macro_F1', ascending=False)
    print("\n[G3-A 核心模型 5-Fold 交叉驗證總表]:")
    print(df_m.to_string(index=False))

    print(f"\n[完成] Step 5～6 耗時 {time.time()-t0:.1f} 秒，報表已儲存至: {REPORT_FILE}")