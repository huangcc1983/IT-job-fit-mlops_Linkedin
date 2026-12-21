import os
import sys
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss, accuracy_score

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENRICHED_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SPLIT_MAP_FILE = os.path.join(BASE_DIR, "step4_split_map.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step6_ablation_tuning_report.txt")
MODEL_PKL_FILE = os.path.join(BASE_DIR, "job_family_classifier_g3a.pkl")
TOP_WEIGHTS_FILE = os.path.join(BASE_DIR, "step6_top_feature_weights.csv")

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

def build_pre(skill_col, extra_cols):
    transformers = [
        ('skills', TfidfVectorizer(
            tokenizer=split_skills, token_pattern=None, lowercase=False,
            min_df=MIN_DF_LOCKED, sublinear_tf=True
        ), skill_col)
    ]
    if extra_cols:
        transformers.append(('certs_stds', 'passthrough', extra_cols))
    return ColumnTransformer(transformers)

if __name__ == "__main__":
    sys.stdout = Logger(REPORT_FILE)
    t0 = time.time()
    print(f"開始執行 Step 7～8 (G3-A: min_df={MIN_DF_LOCKED}, tfidf)：特徵消融 + C 參數調校 + 20% 封存測試集驗收 + .pkl 匯出...\n")

    df = pd.read_csv(ENRICHED_FILE)
    split_df = pd.read_csv(SPLIT_MAP_FILE)
    df = df.merge(split_df, on='job_link', how='inner')

    df_train = df[df['split'] == 'train'].copy().reset_index(drop=True)
    df_test = df[df['split'] == 'test'].copy().reset_index(drop=True)
    df_train['job_skills_pure'] = df_train['job_skills_pure'].fillna('')
    df_test['job_skills_pure'] = df_test['job_skills_pure'].fillna('')

    cert_cols = [c for c in df_train.columns if c.startswith('cert_') and c != 'cert_count']
    std_cols = [c for c in df_train.columns if c.startswith('std_') and c != 'std_count']
    all_45_cols = cert_cols + std_cols

    # 防呆：剔除訓練集內全為 0 的零變異欄位 (如 std_ISO_42001)
    active_45_cols = [c for c in all_45_cols if df_train[c].nunique() > 1]
    dropped_zero_cols = [c for c in all_45_cols if c not in active_45_cols]
    print(f"訓練集: {len(df_train):,} 筆 | 封存測試集: {len(df_test):,} 筆")
    print(f"45 項證照/框架可用欄: {len(active_45_cols)} 項 | 零變異自動略過: {dropped_zero_cols}")

    y_train = df_train['job_family']
    y_test = df_test['job_family']
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        'f1_macro': 'f1_macro',
        'f1_weighted': 'f1_weighted',
        'accuracy': 'accuracy',
        'neg_log_loss': 'neg_log_loss'
    }

    # ==========================================
    # 1. 特徵消融實驗 (Ablation: 純技能 vs. 純技能+45項證照/框架)
    # ==========================================
    print("\n=== 1. 特徵消融實驗 (5-Fold CV, LogisticRegression C=1.0 balanced) ===")
    ablation_configs = [
        ("A1_僅純技能 (job_skills_pure)", ['job_skills_pure'], []),
        ("A2_純技能 + 45項證照/框架", ['job_skills_pure'] + active_45_cols, active_45_cols),
    ]
    abl_rows = []
    for label, x_cols, ex_cols in ablation_configs:
        pipe = Pipeline([
            ('pre', build_pre('job_skills_pure', ex_cols)),
            ('clf', LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42))
        ])
        cv_out = cross_validate(pipe, df_train[x_cols], y_train, cv=skf, scoring=scoring, n_jobs=-1)
        abl_rows.append({
            '消融組別': label,
            'Macro_F1': round(cv_out['test_f1_macro'].mean(), 4),
            'Weighted_F1': round(cv_out['test_f1_weighted'].mean(), 4),
            'Accuracy': round(cv_out['test_accuracy'].mean(), 4),
            'Log_Loss': round(-cv_out['test_neg_log_loss'].mean(), 4)
        })
    df_abl = pd.DataFrame(abl_rows)
    print(df_abl.to_string(index=False))

    # ==========================================
    # 2. 正則化強度 C 微調 (0.3 / 1.0 / 3.0)
    # ==========================================
    print("\n=== 2. 正則化強度 C 微調 (5-Fold CV, 全特徵 1,599 維) ===")
    X_train_full = df_train[['job_skills_pure'] + active_45_cols]
    X_test_full = df_test[['job_skills_pure'] + active_45_cols]

    tune_rows = []
    for c_val in [0.3, 1.0, 3.0]:
        # LogisticRegression
        p_lr = Pipeline([
            ('pre', build_pre('job_skills_pure', active_45_cols)),
            ('clf', LogisticRegression(C=c_val, class_weight='balanced', max_iter=1000, random_state=42))
        ])
        cv_lr = cross_validate(p_lr, X_train_full, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        tune_rows.append({
            '模型': 'LogisticRegression',
            'C': c_val,
            'Macro_F1': round(cv_lr['test_f1_macro'].mean(), 4),
            'Weighted_F1': round(cv_lr['test_f1_weighted'].mean(), 4),
            'Accuracy': round(cv_lr['test_accuracy'].mean(), 4),
            'Log_Loss': round(-cv_lr['test_neg_log_loss'].mean(), 4)
        })

        # LinearSVC + Calibrated
        p_svc = Pipeline([
            ('pre', build_pre('job_skills_pure', active_45_cols)),
            ('clf', CalibratedClassifierCV(
                LinearSVC(C=c_val, class_weight='balanced', dual='auto', max_iter=2000, random_state=42),
                cv=3, method='sigmoid'
            ))
        ])
        cv_svc = cross_validate(p_svc, X_train_full, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        tune_rows.append({
            '模型': 'LinearSVC + Calibrated',
            'C': c_val,
            'Macro_F1': round(cv_svc['test_f1_macro'].mean(), 4),
            'Weighted_F1': round(cv_svc['test_f1_weighted'].mean(), 4),
            'Accuracy': round(cv_svc['test_accuracy'].mean(), 4),
            'Log_Loss': round(-cv_svc['test_neg_log_loss'].mean(), 4)
        })

    df_tune = pd.DataFrame(tune_rows).sort_values('Macro_F1', ascending=False)
    print(df_tune.to_string(index=False))

    # 依 5-Fold 最高 Macro_F1 挑選最佳候選模型組態
    best_cfg = df_tune.iloc[0]
    best_model_name = best_cfg['模型']
    best_c = float(best_cfg['C'])
    print(f"\n[5-Fold 最佳組態] {best_model_name} (C={best_c}) -> Macro_F1={best_cfg['Macro_F1']:.4f}, Log_Loss={best_cfg['Log_Loss']:.4f}")

    if best_model_name == 'LogisticRegression':
        final_clf = LogisticRegression(C=best_c, class_weight='balanced', max_iter=1000, random_state=42)
    else:
        final_clf = CalibratedClassifierCV(
            LinearSVC(C=best_c, class_weight='balanced', dual='auto', max_iter=2000, random_state=42),
            cv=3, method='sigmoid'
        )

    final_pipe = Pipeline([
        ('pre', build_pre('job_skills_pure', active_45_cols)),
        ('clf', final_clf)
    ])
    final_pipe.fit(X_train_full, y_train)

    # ==========================================
    # 3. 封存 20% 測試集 (14,540 筆) 最終獨立驗收
    # ==========================================
    print("\n=== 3. 封存 20% 測試集 (14,540 筆) 最終獨立驗收 ===")
    y_pred_test = final_pipe.predict(X_test_full)
    y_proba_test = final_pipe.predict_proba(X_test_full)

    test_macro_f1 = f1_score(y_test, y_pred_test, average='macro')
    test_weighted_f1 = f1_score(y_test, y_pred_test, average='weighted')
    test_acc = accuracy_score(y_test, y_pred_test)
    test_ll = log_loss(y_test, y_proba_test, labels=final_pipe.classes_)

    print(f"測試集 Macro_F1    : {test_macro_f1:.4f}")
    print(f"測試集 Weighted_F1 : {test_weighted_f1:.4f}")
    print(f"測試集 Accuracy    : {test_acc:.4f}")
    print(f"測試集 Log_Loss    : {test_ll:.4f}\n")

    print("[各職務家族詳細分類報告 (Precision / Recall / F1 / Support)]:")
    print(classification_report(y_test, y_pred_test, digits=4))

    labels_sorted = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred_test, labels=labels_sorted)
    cm_df = pd.DataFrame(cm, index=[f"真_{c}" for c in labels_sorted], columns=[f"預_{c}" for c in labels_sorted])
    print("[混淆矩陣 Confusion Matrix (列=真實類別, 欄=預測類別)]:")
    print(cm_df.to_string())

    # ==========================================
    # 4. 匯出 .pkl 模型檔與各職務家族代表性特徵權重表
    # ==========================================
    joblib.dump({
        'pipeline': final_pipe,
        'model_name': best_model_name,
        'C': best_c,
        'min_df': MIN_DF_LOCKED,
        'active_45_cols': active_45_cols,
        'dropped_zero_cols': dropped_zero_cols,
        'classes': list(final_pipe.classes_)
    }, MODEL_PKL_FILE)
    print(f"\n[完成] 模型管線已匯出至: {MODEL_PKL_FILE}")

    # 萃取線性權重供分析與後續前端歸因參考 (若為 CalibratedClassifierCV 則取各折基底 estimator 平均權重)
    sk_vocab = final_pipe.named_steps['pre'].named_transformers_['skills'].get_feature_names_out()
    feat_all = [f"skill:{w}" for w in sk_vocab] + [f"cert_std:{c}" for c in active_45_cols]

    clf_obj = final_pipe.named_steps['clf']
    if hasattr(clf_obj, 'coef_'):
        coefs = clf_obj.coef_
        classes_arr = clf_obj.classes_
    elif hasattr(clf_obj, 'calibrated_classifiers_'):
        coefs = np.mean([c.estimator.coef_ for c in clf_obj.calibrated_classifiers_], axis=0)
        classes_arr = clf_obj.classes_
    else:
        coefs = None
        classes_arr = None

    if coefs is not None:
        weight_rows = []
        for idx_c, cls_name in enumerate(classes_arr):
            w_vec = coefs[idx_c]
            top_pos = np.argsort(w_vec)[::-1][:10]
            for r_i, f_i in enumerate(top_pos, 1):
                weight_rows.append({
                    'job_family': cls_name,
                    'rank': r_i,
                    'feature': feat_all[f_i],
                    'weight': round(float(w_vec[f_i]), 4)
                })
        df_weights = pd.DataFrame(weight_rows)
        df_weights.to_csv(TOP_WEIGHTS_FILE, index=False, encoding='utf-8-sig')
        print(f"[完成] 各職務家族 Top 10 正向特徵權重表已匯出至: {TOP_WEIGHTS_FILE}")
        for cls_name in classes_arr:
            sub_w = df_weights[df_weights['job_family'] == cls_name].head(5)
            top_str = ", ".join([f"{r['feature']}({r['weight']:+.2f})" for _, r in sub_w.iterrows()])
            print(f"  - {cls_name}: {top_str}")

    print(f"\n[完成] Step 7～8 全流程耗時 {time.time()-t0:.1f} 秒，報表已儲存至: {REPORT_FILE}")