"""
純 Python 本地端履歷 / JD 關鍵字自動萃取模組（零 Streamlit、零 API 成本）。
支援特殊符號邊界比對（如 c++、c#、.net、node.js、ci/cd），不破壞既有詞表結構。
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence

# 常見證照／標準別名補充（將口語/簡稱對應回 active_45_cols 的標準欄位名）
CERT_STD_ALIASES: Dict[str, List[str]] = {
    "cert_AWS": ["aws certified", "solutions architect", "sysops administrator", "aws certification"],
    "cert_Azure": ["azure certified", "az-900", "az-104", "az-305", "microsoft certified: azure"],
    "cert_GCP": ["gcp certified", "google cloud certified", "professional cloud architect"],
    "cert_CKA_K8s": ["cka", "ckad", "cks", "certified kubernetes"],
    "cert_PMP": ["pmp", "project management professional"],
    "cert_CISSP": ["cissp"],
    "cert_CISM": ["cism"],
    "cert_CISA": ["cisa"],
    "cert_CompTIA_SecurityPlus": ["security+", "sec+", "comptia security"],
    "cert_CompTIA_NetworkPlus": ["network+", "net+", "comptia network"],
    "cert_CompTIA_APlus": ["a+", "comptia a+"],
    "cert_CompTIA_LinuxPlus": ["linux+", "comptia linux"],
    "cert_CCNA": ["ccna"],
    "cert_CCNP": ["ccnp"],
    "std_ISO_27001": ["iso 27001", "iso27001", "iso/iec 27001"],
    "std_ITIL": ["itil", "itil v4", "itil 4"],
    "std_COBIT": ["cobit"],
    "std_TOGAF": ["togaf"],
    "std_PRINCE2": ["prince2"],
    "std_SAFe": ["safe agilist", "scaled agile"],
}


def _compile_token_pattern(term: str) -> re.Pattern:
    """
    為英文技能與特殊符號（c++ / c# / .net / ci/cd）建立安全邊界正則，
    避免標準 \\b 在 + / # / . 等非單字字元上比對失敗。
    """
    escaped = re.escape(term.strip().lower())
    return re.compile(rf"(?<![a-z0-9_+#.]){escaped}(?![a-z0-9_+#.])", re.IGNORECASE)


def extract_profile_from_text(
    raw_text: str,
    cert_options: Sequence[str],
    std_options: Sequence[str],
    skill_options: Sequence[str],
    max_skills: int = 25,
) -> Dict[str, List[str]]:
    """
    從使用者貼上的履歷摘要或 JD 文本中，本地毫秒級萃取出符合目錄的證照、管理標準與實務技能。
    """
    text = str(raw_text or "").strip()
    if not text:
        return {"certs": [], "stds": [], "skills": []}

    matched_certs: List[str] = []
    matched_stds: List[str] = []

    def _match_flag_list(options: Sequence[str]) -> List[str]:
        hits: List[str] = []
        for col in options:
            clean_lbl = re.sub(r"^(?:cert_|std_)", "", str(col)).replace("_", " ").strip()
            candidates = [clean_lbl] + CERT_STD_ALIASES.get(str(col), [])
            for cand in candidates:
                if len(cand) < 2:
                    continue
                pat = _compile_token_pattern(cand)
                if pat.search(text):
                    hits.append(str(col))
                    break
        return hits

    matched_certs = _match_flag_list(cert_options)
    matched_stds = _match_flag_list(std_options)

    # 技能由長到短比對，避免短詞重複干擾，並以出現位置/長度保持穩定排序
    sorted_skills = sorted(
        [str(s) for s in skill_options if len(str(s).strip()) >= 2],
        key=lambda x: (-len(x), x.lower()),
    )
    matched_skills: List[str] = []
    seen_low = set()
    for sk in sorted_skills:
        sk_low = sk.lower()
        if sk_low in seen_low:
            continue
        if _compile_token_pattern(sk).search(text):
            matched_skills.append(sk)
            seen_low.add(sk_low)
            if len(matched_skills) >= max_skills:
                break

    matched_skills.sort(key=lambda x: x.lower())
    return {
        "certs": matched_certs,
        "stds": matched_stds,
        "skills": matched_skills,
    }
