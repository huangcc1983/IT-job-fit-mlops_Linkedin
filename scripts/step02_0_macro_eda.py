import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSTINGS_FILE = os.path.join(BASE_DIR, "linkedin_job_postings.csv")

df = pd.read_csv(POSTINGS_FILE, usecols=["job_title", "search_position"])
title = df["job_title"].fillna("").str.lower()

conditions = [
    title.str.contains(r"nurse|medical|clinical|health|pharmac|therapist|doctor|hospital|dental|caregiver|rn\b", regex=True),
    title.str.contains(r"sales|retail|store|cashier|customer service|account executive|restaurant|chef|cook|server|hotel|barista", regex=True),
    title.str.contains(r"software|developer|data |cloud|devops|cyber|infosec|network|systems? admin|help\s?desk|\bit\b|information technology|scrum|agile", regex=True),
    title.str.contains(r"mechanical|civil|electrical|construction|manufacturing|industrial|hvac|technician|maintenance|mechanic|warehouse|driver|logistics|truck", regex=True),
    title.str.contains(r"accountant|accounting|finance|financial|audit|tax|bank|attorney|legal|counsel|paralegal|underwriter", regex=True),
    title.str.contains(r"manager|director|coordinator|administrator|assistant|human resources|\bhr\b|recruiter|operations|analyst|consultant|marketing", regex=True),
    title.str.contains(r"teacher|professor|instructor|tutor|education|school|student", regex=True),
]

choices = [
    "醫療與照護 (Healthcare)",
    "零售、餐飲與業務 (Retail/Sales/Hospitality)",
    "資訊科技與數據 (IT/Tech/Data - 粗估)",
    "傳統工程、製造與物流 (Eng/Mfg/Logistics)",
    "財務、會計與法務 (Finance/Legal)",
    "一般行政、人資與營運管理 (Admin/HR/Ops)",
    "教育與學術 (Education)",
]

df["macro_domain"] = np.select(conditions, choices, default="其他職類 (Others)")

vc = df["macro_domain"].value_counts()
pct = (vc / len(df) * 100).round(2)
res = pd.DataFrame({"筆數": vc, "佔比(%)": pct})
print(f"=== 全母體 ({len(df):,} 筆) 粗估職類領域分佈 ===")
print(res.to_string())