import ast
import json
import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENRICHED_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SPLIT_MAP_FILE = os.path.join(BASE_DIR, "step4_split_map.csv")
CATALOG_FILE = os.path.join(BASE_DIR, "step8_ui_catalog.json")
OUT_CSV = os.path.join(BASE_DIR, "step8_ridge_salary_premium.csv")
OUT_JSON = os.path.join(BASE_DIR, "step8_ridge_salary_metrics.json")


def split_skills(val):
    if pd.isna(val):
        return []
    txt = str(val).strip()
    if txt in ("", "[]", "{}", "nan", "None", "null"):
        return []
    if txt.startswith("[") and txt.endswith("]"):
        try:
            parsed = ast.literal_eval(txt)
            if isinstance(parsed, list):
                return [str(x).strip().strip("'\"") for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [x.strip().strip("'\"[]") for x in txt.replace(";", ",").split(",") if x.strip()]


def strip_prefix(col_name: str) -> str:
    s = str(col_name)
    if s.startswith("cert_"):
        return s[5:]
    if s.startswith("std_"):
        return s[4:]
    return s


def main():
    df = pd.read_csv(ENRICHED_FILE, low_memory=False)
    if os.path.exists(SPLIT_MAP_FILE) and "job_link" in df.columns:
        split_df = pd.read_csv(SPLIT_MAP_FILE, low_memory=False)
        if "job_link" in split_df.columns:
            df = df.merge(split_df[["job_link"]].drop_duplicates(), on="job_link", how="inner")

    df["salary_usd_est"] = pd.to_numeric(df["salary_usd_est"], errors="coerce")
    sub = df[df["salary_usd_est"].notna() & (df["salary_usd_est"] > 0)].copy()
    if "search_country" in sub.columns:
        sub_us = sub[sub["search_country"] == "United States"]
        if len(sub_us) > 0:
            sub = sub_us.copy()
    sub = sub.reset_index(drop=True)

    with open(CATALOG_FILE, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    cert_cols_all = [c for c in catalog.get("certs_and_stds_priority", []) if c in sub.columns]
    skills_pool = set(catalog.get("skills_supporting", []))
    skill_col = "job_skills_pure" if "job_skills_pure" in sub.columns else "job_skills"

    # 1. 控制變數：職務家族 One-Hot
    ohe = OneHotEncoder(sparse_output=True, handle_unknown="ignore")
    X_fam = ohe.fit_transform(sub[["job_family"]].fillna("Unknown"))
    fam_names = [f"fam::{c}" for c in ohe.categories_[0]]

    # 2. 證照與管理框架（僅納入美國年薪子集樣本數 >= 10 者）
    kept_cert_cols = []
    cert_counts = {}
    for c in cert_cols_all:
        cnt = int((pd.to_numeric(sub[c], errors="coerce").fillna(0) > 0).sum())
        if cnt >= 10:
            kept_cert_cols.append(c)
            cert_counts[c] = cnt

    if kept_cert_cols:
        X_cert = csr_matrix(
            (sub[kept_cert_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values > 0).astype(np.float64)
        )
    else:
        X_cert = csr_matrix((len(sub), 0))

    # 3. 實務技能二元矩陣（僅納入美國年薪子集樣本數 >= 10 者）
    skill_lists = sub[skill_col].apply(lambda v: [s for s in set(split_skills(v)) if s in skills_pool])
    skill_freq = {}
    for sl in skill_lists:
        for s in sl:
            skill_freq[s] = skill_freq.get(s, 0) + 1

    kept_skills = sorted([s for s, cnt in skill_freq.items() if cnt >= 10])
    skill_to_idx = {s: i for i, s in enumerate(kept_skills)}
    rows_idx, cols_idx = [], []
    for r_i, sl in enumerate(skill_lists):
        for s in sl:
            if s in skill_to_idx:
                rows_idx.append(r_i)
                cols_idx.append(skill_to_idx[s])
    X_skill = csr_matrix(
        (np.ones(len(rows_idx), dtype=np.float64), (rows_idx, cols_idx)),
        shape=(len(sub), len(kept_skills)),
    )

    X_all = hstack([X_fam, X_cert, X_skill]).tocsr()
    y = sub["salary_usd_est"].values.astype(np.float64)

    # 4. 5-Fold CV 挑選最佳正則化強度 alpha 並計算泛化誤差
    alphas = [1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    ridge_cv = RidgeCV(alphas=alphas, cv=kf)
    ridge_cv.fit(X_all, y)
    best_alpha = float(ridge_cv.alpha_)

    oof_pred = cross_val_predict(Ridge(alpha=best_alpha), X_all, y, cv=kf)
    cv_r2 = float(r2_score(y, oof_pred))
    cv_mae = float(mean_absolute_error(y, oof_pred))

    # 5. 整理特徵溢價表（排除控制變數 fam::）
    coefs = ridge_cv.coef_
    offset_cert = X_fam.shape[1]
    offset_skill = offset_cert + X_cert.shape[1]

    records = []
    for i, c in enumerate(kept_cert_cols):
        w = float(coefs[offset_cert + i])
        records.append({
            "feature_raw": c,
            "feature_label": strip_prefix(c),
            "feature_type": "證照/管理框架",
            "coef_usd": round(w, 0),
            "sample_count": cert_counts[c],
            "direction": "正向溢價 (+)" if w >= 0 else "負向折價 (-)",
        })

    for i, s in enumerate(kept_skills):
        w = float(coefs[offset_skill + i])
        records.append({
            "feature_raw": f"skill:{s}",
            "feature_label": s,
            "feature_type": "實務技能",
            "coef_usd": round(w, 0),
            "sample_count": skill_freq[s],
            "direction": "正向溢價 (+)" if w >= 0 else "負向折價 (-)",
        })

    out_df = pd.DataFrame(records).sort_values("coef_usd", ascending=False).reset_index(drop=True)
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    metrics = {
        "n_samples": int(len(sub)),
        "best_alpha": best_alpha,
        "cv_r2": round(cv_r2, 4),
        "cv_mae_usd": round(cv_mae, 0),
        "intercept_usd": round(float(ridge_cv.intercept_), 0),
        "n_certs_used": int(len(kept_cert_cols)),
        "n_skills_used": int(len(kept_skills)),
        "n_total_features": int(X_all.shape[1]),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("=== Ridge 迴歸薪資溢價模型訓練完成 ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("\n--- 正向年薪溢價 Top 8 ---")
    print(out_df.head(8)[["feature_type", "feature_label", "coef_usd", "sample_count"]].to_string(index=False))
    print("\n--- 負向年薪折價 Top 5 ---")
    print(out_df.tail(5)[["feature_type", "feature_label", "coef_usd", "sample_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
