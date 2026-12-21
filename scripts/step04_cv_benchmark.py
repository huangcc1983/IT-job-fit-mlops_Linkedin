import os
import sys
import math
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SPLIT_MAP_FILE = os.path.join(BASE_DIR, "step4_split_map.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step4_cv_benchmark_report.txt")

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

def safe_mwu_pvalue(x, y):
    """不依賴 scipy 之雙尾 Mann-Whitney U 檢定 p-value (含同分與連續性校正)"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    n1, n2 = len(x), len(y)
    if n1 < 5 or n2 < 5:
        return np.nan
    combined = np.concatenate([x, y])
    ranks = pd.Series(combined).rank(method='average').to_numpy()
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    _, counts = np.unique(combined, return_counts=True)
    N = n1 + n2
    tie_term = np.sum(counts ** 3 - counts) / (N * (N - 1)) if N > 1 else 0.0
    sigma = np.sqrt((n1 * n2 / 12.0) * (N + 1 - tie_term))
    if sigma == 0:
        return np.nan
    z = (abs(u1 - mu) - 0.5) / sigma
    return float(math.erfc(max(z, 0.0) / math.sqrt(2.0)))

if __name__ == "__main__":
    sys.stdout = Logger(REPORT_FILE)
    t0 = time.time()
    print("開始執行 Step 4：美國年薪辛普森悖論拆解 + 80/20 分層封存 + G3 詞頻門檻與 5 大模型 5-Fold CV 評測...\n")

    df = pd.read_csv(INPUT_FILE)
    df['job_skills_pure'] = df['job_skills_pure'].fillna('')
    total_rows = len(df)

    cert_cols = [c for c in df.columns if c.startswith('cert_') and c != 'cert_count']
    std_cols = [c for c in df.columns if c.startswith('std_') and c != 'std_count']
    all_45_cols = cert_cols + std_cols
    print(f"載入 Step 3 特徵資料集: {total_rows:,} 筆 | 證照欄 {len(cert_cols)} 項 + 框架欄 {len(std_cols)} 項 = {len(all_45_cols)} 項")

    # ==========================================
    # 1. 美國年薪「辛普森悖論」同職務家族內分層檢核 (Mid senior 為主)
    # ==========================================
    print("\n=== 1. 美國境內年薪「同職務家族內」分層檢核 (控管職務與職級混淆，驗證辛普森悖論) ===")
    us_mid = df[(df['search_country'] == 'United States') &
                (df['job_level'] == 'Mid senior') &
                (df['salary_usd_est'].notna())].copy()

    rows_sal = []
    for fam in sorted(us_mid['job_family'].unique()):
        sub = us_mid[us_mid['job_family'] == fam]
        g0 = sub.loc[sub['has_any_cert_or_std'] == 0, 'salary_usd_est']
        g1 = sub.loc[sub['has_any_cert_or_std'] == 1, 'salary_usd_est']
        g_pure_cert = sub.loc[sub['has_any_cert'] == 1, 'salary_usd_est']
        if len(g0) >= 10 and len(g1) >= 10:
            pval = safe_mwu_pvalue(g1, g0)
            med0, med1 = g0.median(), g1.median()
            diff = med1 - med0
            diff_pct = diff / med0 * 100
            rows_sal.append({
                '職務家族': fam,
                '無要求(n)': len(g0),
                '無要求中位數': round(med0, 0),
                '含證照/框架(n)': len(g1),
                '含證照/框架中位數': round(med1, 0),
                '同類差額(USD)': round(diff, 0),
                '差幅(%)': round(diff_pct, 2),
                '純證照中位數': round(g_pure_cert.median(), 0) if len(g_pure_cert) > 0 else np.nan,
                'p-value': round(pval, 4) if pd.notna(pval) else np.nan
            })
    df_sal_check = pd.DataFrame(rows_sal)
    print(df_sal_check.to_string(index=False))

    # ==========================================
    # 2. 鎖定 80/20 分層切分 (封存 20% Hold-out Test Set，嚴防洩漏)
    # ==========================================
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=0.20,
        stratify=df['job_family'],
        random_state=42
    )
    split_map = pd.DataFrame({
        'job_link': df['job_link'],
        'split': np.where(df.index.isin(train_idx), 'train', 'test')
    })
    split_map.to_csv(SPLIT_MAP_FILE, index=False)

    df_train = df.loc[train_idx].copy().reset_index(drop=True)
    df_test = df.loc[test_idx].copy().reset_index(drop=True)
    print(f"\n=== 2. 80/20 分層切分鎖定完成 (已輸出 {os.path.basename(SPLIT_MAP_FILE)}) ===")
    print(f"訓練集 (Train, 供 5-Fold CV): {len(df_train):,} 筆 | 保留測試集 (Hold-out Test, 封存不動): {len(df_test):,} 筆")

    X_train = df_train[['job_skills_pure'] + all_45_cols]
    y_train = df_train['job_family']

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        'f1_macro': 'f1_macro',
        'f1_weighted': 'f1_weighted',
        'accuracy': 'accuracy',
        'neg_log_loss': 'neg_log_loss'
    }

    def build_preprocessor(min_df_val, mode='binary'):
        if mode == 'binary':
            vec = CountVectorizer(
                tokenizer=split_skills, token_pattern=None, lowercase=False,
                binary=True, min_df=min_df_val
            )
        else:
            vec = TfidfVectorizer(
                tokenizer=split_skills, token_pattern=None, lowercase=False,
                min_df=min_df_val, sublinear_tf=True
            )
        return ColumnTransformer([
            ('skills', vec, 'job_skills_pure'),
            ('certs_stds', 'passthrough', all_45_cols)
        ])

    # ==========================================
    # 3. 決策閘門 G3 實測：技能詞頻門檻 (100 / 300 / 500) x 編碼方式 (Binary vs TF-IDF)
    # ==========================================
    print("\n=== 3. 決策閘門 G3 實測：詞頻門檻 x 編碼方式 (5-Fold CV, LogisticRegression balanced) ===")
    g3_results = []
    for min_df_val in [100, 300, 500]:
        for mode in ['binary', 'tfidf']:
            t_run = time.time()
            pre = build_preprocessor(min_df_val, mode=mode)
            pre_check = build_preprocessor(min_df_val, mode=mode)
            pre_check.fit(X_train)
            vocab_n = len(pre_check.named_transformers_['skills'].vocabulary_)

            pipe = Pipeline([
                ('pre', pre),
                ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
            ])
            cv_out = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1)
            sec = time.time() - t_run
            row = {
                'min_df(訓練集)': min_df_val,
                '編碼方式': mode,
                '純技能特徵數': vocab_n,
                '總特徵數(+45)': vocab_n + len(all_45_cols),
                'Macro_F1': round(cv_out['test_f1_macro'].mean(), 4),
                'Macro_F1_SD': round(cv_out['test_f1_macro'].std(), 4),
                'Weighted_F1': round(cv_out['test_f1_weighted'].mean(), 4),
                'Accuracy': round(cv_out['test_accuracy'].mean(), 4),
                'Log_Loss': round(-cv_out['test_neg_log_loss'].mean(), 4),
                '耗時(s)': round(sec, 1)
            }
            g3_results.append(row)
            sys.stdout.terminal.write(
                f"  [G3 進度] min_df={min_df_val:3d} | {mode:6s} | 技能={vocab_n:4d} | "
                f"Macro F1={row['Macro_F1']:.4f} | LogLoss={row['Log_Loss']:.4f} ({sec:.1f}s)\n"
            )
            sys.stdout.terminal.flush()

    df_g3 = pd.DataFrame(g3_results)
    print("\n[G3 詞頻門檻與編碼評測總表]:")
    print(df_g3.to_string(index=False))

    best_mode_300 = df_g3[df_g3['min_df(訓練集)'] == 300].sort_values('Macro_F1', ascending=False).iloc[0]['編碼方式']

    # ==========================================
    # 4. Scikit-Learn 演算法地圖 5 大模型基準對照 (固定 min_df=300, 最佳編碼)
    # ==========================================
    print(f"\n=== 4. Scikit-Learn 演算法地圖 5 大模型橫向評測 (5-Fold CV, 統一基準 min_df=300, mode={best_mode_300}) ===")
    models = {
        '1_ComplementNB (Text Baseline)': ComplementNB(alpha=1.0),
        '2_LinearSVC + Calibrated (Map #1)': CalibratedClassifierCV(
            LinearSVC(class_weight='balanced', dual='auto', max_iter=2000, random_state=42),
            cv=3, method='sigmoid'
        ),
        '3_LogisticRegression (線性首選)': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=42
        ),
        '4_SGDClassifier_LogLoss (百萬擴充組)': SGDClassifier(
            loss='log_loss', class_weight='balanced', max_iter=1000, random_state=42
        ),
        '5_RandomForest (非線性整合組)': RandomForestClassifier(
            n_estimators=200, max_depth=35, min_samples_leaf=2,
            class_weight='balanced_subsample', n_jobs=-1, random_state=42
        ),
    }

    model_rows = []
    for name, clf in models.items():
        t_run = time.time()
        pipe = Pipeline([
            ('pre', build_preprocessor(300, mode=best_mode_300)),
            ('clf', clf)
        ])
        outer_jobs = 1 if 'RandomForest' in name else -1
        cv_out = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=outer_jobs)
        sec = time.time() - t_run
        row = {
            '模型名稱': name,
            'Macro_F1': round(cv_out['test_f1_macro'].mean(), 4),
            'Macro_F1_SD': round(cv_out['test_f1_macro'].std(), 4),
            'Weighted_F1': round(cv_out['test_f1_weighted'].mean(), 4),
            'Accuracy': round(cv_out['test_accuracy'].mean(), 4),
            'Log_Loss': round(-cv_out['test_neg_log_loss'].mean(), 4),
            '耗時(s)': round(sec, 1)
        }
        model_rows.append(row)
        sys.stdout.terminal.write(
            f"  [模型進度] {name:36s} | Macro F1={row['Macro_F1']:.4f} | LogLoss={row['Log_Loss']:.4f} ({sec:.1f}s)\n"
        )
        sys.stdout.terminal.flush()

    df_models = pd.DataFrame(model_rows).sort_values('Macro_F1', ascending=False)
    print("\n[5 大模型 5-Fold 交叉驗證總表 (依 Macro F1 排序)]:")
    print(df_models.to_string(index=False))

    print(f"\n[完成] Step 4 全流程耗時 {time.time()-t0:.1f} 秒，報表已儲存至: {REPORT_FILE}")