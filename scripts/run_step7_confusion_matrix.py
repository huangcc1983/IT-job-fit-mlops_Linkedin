import ast
import os
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from predictor_engine import JobFamilyPredictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PKL_FILE = os.path.join(BASE_DIR, "job_family_classifier_g3a.pkl")
ENRICHED_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SPLIT_MAP_FILE = os.path.join(BASE_DIR, "step4_split_map.csv")
OUT_CM_CSV = os.path.join(BASE_DIR, "step7_confusion_matrix.csv")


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


def main():
    print("載入模型與資料中...")
    predictor = JobFamilyPredictor(MODEL_PKL_FILE)
    df = pd.read_csv(ENRICHED_FILE, low_memory=False)
    split_df = pd.read_csv(SPLIT_MAP_FILE, low_memory=False)

    # 自動偵測切分欄位中標記為 test 的樣本
    split_col = None
    for c in split_df.columns:
        if c == "job_link":
            continue
        vals = split_df[c].astype(str).str.lower().unique()
        if any("test" in v for v in vals):
            split_col = c
            break

    if split_col is None:
        raise ValueError(f"在 step4_split_map.csv 找不到 test 標記欄位，現有欄位：{list(split_df.columns)}")

    test_links = split_df[split_df[split_col].astype(str).str.lower().str.contains("test")][["job_link"]].drop_duplicates()
    test_df = df.merge(test_links, on="job_link", how="inner").reset_index(drop=True)
    print(f"已鎖定封存測試集：{len(test_df):,} 筆（切分欄位：{split_col}）")

    active_cert_cols = [c for c in predictor.active_45_cols if c in test_df.columns]
    skill_col = "job_skills_pure" if "job_skills_pure" in test_df.columns else "job_skills"

    # 預先轉成布林矩陣加速逐筆讀取
    cert_matrix = (
        test_df[active_cert_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values > 0
        if active_cert_cols
        else None
    )
    skill_series = test_df[skill_col].tolist()

    y_true = test_df["job_family"].astype(str).tolist()
    y_pred = []
    total = len(test_df)

    for i in range(total):
        certs = [active_cert_cols[j] for j in range(len(active_cert_cols)) if cert_matrix[i, j]] if cert_matrix is not None else []
        skills = split_skills(skill_series[i])
        pred_out = predictor.predict(certs, skills)
        y_pred.append(str(pred_out["top_job_family"]))
        if (i + 1) % 3000 == 0 or (i + 1) == total:
            print(f"推論進度：{i + 1:,} / {total:,}")

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    labels = sorted(list(set(y_true)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(OUT_CM_CSV, index_label="true_family", encoding="utf-8-sig")

    print("\n=== 封存測試集混淆矩陣匯出完成 ===")
    print(f"測試集筆數：{total:,}")
    print(f"Accuracy  ：{acc:.4f}")
    print(f"Macro F1  ：{macro_f1:.4f}")
    print(f"已儲存檔案：{OUT_CM_CSV}")
    print("\n6x6 混淆矩陣（列 = 真實家族，欄 = 預測家族）：")
    print(cm_df.to_string())


if __name__ == "__main__":
    main()
