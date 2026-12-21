import ast
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def split_skills(val):
    """供 joblib 反序列化 pipeline 內部自訂分詞函式時使用。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if str(x).strip()]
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


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PKL_FILE = os.path.join(BASE_DIR, "job_family_classifier_g3a.pkl")
ENRICHED_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SPLIT_MAP_FILE = os.path.join(BASE_DIR, "step4_split_map.csv")


def _find_split_col(df: pd.DataFrame) -> str:
    for c in df.columns:
        cl = c.lower()
        if "split" in cl or "set" in cl or "is_test" in cl:
            return c
    raise ValueError(f"在 step4_split_map.csv 中找不到切分欄位，現有欄位：{list(df.columns)}")


def _extract_test_set(df_enriched: pd.DataFrame, df_split: pd.DataFrame) -> pd.DataFrame:
    split_col = _find_split_col(df_split)
    s_vals = df_split[split_col].astype(str).str.lower().str.strip()
    test_mask = s_vals.isin(["test", "testing", "val_test", "1", "true"])
    test_links = df_split.loc[test_mask, ["job_link"]].drop_duplicates()

    merged = df_enriched.merge(test_links, on="job_link", how="inner")
    if len(merged) == 0:
        raise ValueError("測試集筆數為 0，請確認 step4_split_map.csv 的 test 標籤名稱。")
    return merged


def _build_pipeline_input(bundle: dict, df_test: pd.DataFrame) -> pd.DataFrame:
    cert_cols = list(bundle.get("active_45_cols") or [])
    skill_col = (
        "job_skills_pure"
        if "job_skills_pure" in df_test.columns
        else ("job_skills" if "job_skills" in df_test.columns else "")
    )

    out = pd.DataFrame(index=df_test.index)
    if skill_col:
        out["job_skills_pure"] = df_test[skill_col].apply(split_skills)
        if skill_col != "job_skills_pure":
            out[skill_col] = df_test[skill_col]
    else:
        out["job_skills_pure"] = [[] for _ in range(len(df_test))]

    for col in cert_cols:
        if col in df_test.columns:
            out[col] = pd.to_numeric(df_test[col], errors="coerce").fillna(0).astype(int)
        else:
            out[col] = 0

    return out


def _predict_proba_from_bundle(bundle, df_test: pd.DataFrame):
    if isinstance(bundle, dict) and "pipeline" in bundle:
        pipe = bundle["pipeline"]
        classes = list(bundle.get("classes", getattr(pipe, "classes_", [])))
        X_in = _build_pipeline_input(bundle, df_test)
        probs = pipe.predict_proba(X_in)
        return probs, classes

    raise RuntimeError(f"無法解析模型結構：{type(bundle)}")


def main():
    print("1. 讀取封存模型與測試集資料...")
    bundle = joblib.load(MODEL_PKL_FILE)
    df_enriched = pd.read_csv(ENRICHED_FILE, low_memory=False)
    df_split = pd.read_csv(SPLIT_MAP_FILE, low_memory=False)

    df_test = _extract_test_set(df_enriched, df_split)
    y_true = df_test["job_family"].astype(str).to_numpy()
    print(f"   封存測試集總筆數：{len(df_test):,} 筆")
    print(f"   模型資訊：{bundle.get('model_name')} | C={bundle.get('C')} | min_df={bundle.get('min_df')}")

    probs, classes = _predict_proba_from_bundle(bundle, df_test)
    classes_arr = np.array([str(c) for c in classes])

    max_probs = probs.max(axis=1)
    pred_idx = probs.argmax(axis=1)
    y_pred = classes_arr[pred_idx]

    base_acc = accuracy_score(y_true, y_pred)
    base_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"   [基準核對] 無門檻 (Argmax) -> Accuracy = {base_acc:.4f}, Macro F1 = {base_f1:.4f}\n")

    thresholds = [None, 0.35, 0.40, 0.45, 0.50]
    rows = []
    n_total = len(y_true)

    for th in thresholds:
        if th is None:
            mask = np.ones(n_total, dtype=bool)
            label = "無硬性截斷 (Argmax)"
        else:
            mask = max_probs >= th
            label = f"α = {th:.2f}"

        n_pass = int(mask.sum())
        cov_pct = n_pass / n_total * 100.0
        abstain_pct = 100.0 - cov_pct

        if n_pass > 0:
            sel_acc = accuracy_score(y_true[mask], y_pred[mask]) * 100.0
            sel_f1 = f1_score(y_true[mask], y_pred[mask], average="macro")
        else:
            sel_acc = float("nan")
            sel_f1 = float("nan")

        rows.append({
            "門檻設定": label,
            "通過筆數": f"{n_pass:,} / {n_total:,}",
            "覆蓋率 (Coverage)": f"{cov_pct:.2f}%",
            "通過門檻準確率": f"{sel_acc:.2f}%",
            "通過門檻 Macro F1": f"{sel_f1:.4f}",
            "落入灰色觀察區比例": f"{abstain_pct:.2f}%",
        })

    df_res = pd.DataFrame(rows)
    print("=== 封存測試集（14,540 筆）信心門檻敏感度實測表 ===")
    print(df_res.to_string(index=False))

    q_vals = np.quantile(max_probs, [0.05, 0.10, 0.25, 0.50, 0.75])
    print("\n=== Top-1 最高預測機率 (P_max) 分位數分布 ===")
    print(
        f"P5={q_vals[0]:.4f} | P10={q_vals[1]:.4f} | "
        f"Q1={q_vals[2]:.4f} | Median={q_vals[3]:.4f} | Q3={q_vals[4]:.4f}"
    )


if __name__ == "__main__":
    main()