import ast
import os
from collections import Counter
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENRICHED_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SPLIT_MAP_FILE = os.path.join(BASE_DIR, "step4_split_map.csv")
OUT_CSV = os.path.join(BASE_DIR, "step8_family_prevalence.csv")


def parse_skills(val):
    if pd.isna(val):
        return set()
    txt = str(val).strip()
    if txt in ("", "[]", "{}", "nan", "None", "null"):
        return set()
    items = None
    if txt.startswith("[") and txt.endswith("]"):
        try:
            parsed = ast.literal_eval(txt)
            if isinstance(parsed, list):
                items = parsed
        except Exception:
            items = None
    if items is None:
        items = txt.replace(";", ",").split(",")
    return {str(x).strip().strip("'\"[]").lower() for x in items if str(x).strip().strip("'\"[]")}


def main():
    print("讀取欄位結構中...", flush=True)
    header_cols = pd.read_csv(ENRICHED_FILE, nrows=0).columns.tolist()
    skill_col = "job_skills_pure" if "job_skills_pure" in header_cols else "job_skills"
    cert_cols = [c for c in header_cols if c.startswith(("cert_", "std_"))]
    use_cols = [c for c in ["job_link", "job_family", skill_col] + cert_cols if c in header_cols]

    print(f"載入必要欄位（共 {len(use_cols)} 欄）...", flush=True)
    df = pd.read_csv(ENRICHED_FILE, usecols=use_cols, low_memory=False)
    if os.path.exists(SPLIT_MAP_FILE) and "job_link" in df.columns:
        split_df = pd.read_csv(SPLIT_MAP_FILE, usecols=["job_link"]).drop_duplicates()
        df = df.merge(split_df, on="job_link", how="inner")
    print(f"分析母體筆數：{len(df):,} 筆", flush=True)

    rows = []
    for fam, grp in df.groupby("job_family"):
        n_jobs = len(grp)

        skill_counter = Counter()
        for val in grp[skill_col]:
            skill_counter.update(parse_skills(val))

        for rank, (skill, cnt) in enumerate(skill_counter.most_common(20), start=1):
            rows.append({
                "job_family": fam,
                "feature_type": "skill",
                "rank": rank,
                "feature_name": skill,
                "job_count": int(cnt),
                "family_total_jobs": int(n_jobs),
                "prevalence_pct": round(cnt / n_jobs * 100.0, 2),
            })

        cert_counts = []
        for col in cert_cols:
            cnt = int((pd.to_numeric(grp[col], errors="coerce").fillna(0) > 0).sum())
            if cnt > 0:
                cert_counts.append((col, cnt))
        cert_counts.sort(key=lambda x: x[1], reverse=True)

        for rank, (col, cnt) in enumerate(cert_counts[:20], start=1):
            rows.append({
                "job_family": fam,
                "feature_type": "cert_std",
                "rank": rank,
                "feature_name": col,
                "job_count": int(cnt),
                "family_total_jobs": int(n_jobs),
                "prevalence_pct": round(cnt / n_jobs * 100.0, 2),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n已匯出：{OUT_CSV}\n", flush=True)

    data_ai = out_df[out_df["job_family"].astype(str).str.startswith("3_")]
    print("=== 3_數據與人工智慧 (Data/AI) 真實普及率 Top 10【實務技能】 ===")
    print(data_ai[(data_ai["feature_type"] == "skill") & (data_ai["rank"] <= 10)][
        ["rank", "feature_name", "job_count", "prevalence_pct"]
    ].to_string(index=False))

    print("\n=== 3_數據與人工智慧 (Data/AI) 真實普及率 Top 10【證照/框架】 ===")
    print(data_ai[(data_ai["feature_type"] == "cert_std") & (data_ai["rank"] <= 10)][
        ["rank", "feature_name", "job_count", "prevalence_pct"]
    ].to_string(index=False))

    print("\n=== 6 大職務家族【實務技能普及率 Top 5】總覽 ===")
    for fam, grp in out_df[(out_df["feature_type"] == "skill") & (out_df["rank"] <= 5)].groupby("job_family"):
        top5 = ", ".join(f"{r.feature_name} ({r.prevalence_pct:.1f}%)" for r in grp.itertuples())
        print(f"- {fam}: {top5}")


if __name__ == "__main__":
    main()
