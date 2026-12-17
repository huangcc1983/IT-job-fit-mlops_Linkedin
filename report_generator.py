"""
純 Python 綜合 PDF 診斷報告生成模組（零 Streamlit 依賴）。
採用「深午夜藍表頭 ＋ 潔淨淺色內頁」2 頁顧問級版面：
- 內建中英混排字寬斷行器（_wrap_cjk_text），根治英文字母後方異常換行與字距拉裂
- 一、輸入條件（三類分列）與首選／次選家族定位特性
- 二、雙維度市場對照（首選／次選之普及率 Top-3 ＋ 區辨權重 Top-3）與補強行動策略
- 三、美國有效年薪子集參考（中位數 / Q1-Q3 / Min-Max）、已具備項目行情與 RidgeCV 正向補強溢價
"""

from __future__ import annotations

from datetime import datetime
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from llm_advisor import analyze_top_feature_alignment

FAMILY_ACCENT_PALETTE: Dict[str, Tuple[str, str]] = {
    "1_專案與產品管理 (PM/Agile)": ("#FBBF24", "#B45309"),
    "2_資訊安全與合規 (InfoSec)": ("#FB7185", "#BE123C"),
    "3_數據與人工智慧 (Data/AI)": ("#A78BFA", "#6D28D9"),
    "4_雲端與基礎架構 (Cloud/Infra)": ("#38BDF8", "#0284C7"),
    "5_軟體工程與開發 (Software Dev)": ("#34D399", "#047857"),
    "6_IT支援與系統維運 (IT Support/Ops)": ("#2DD4BF", "#0F766E"),
}

DEFAULT_FAMILY_TRAITS: Dict[str, Tuple[str, str]] = {
    "1_專案與產品管理 (PM/Agile)": (
        "敏捷專案舵手",
        "聚焦產品路線圖、跨團隊交付協調、利害關係人管理與專案治理（Agile / Scrum / PMP）。",
    ),
    "2_資訊安全與合規 (InfoSec)": (
        "資安防禦守門員",
        "聚焦風險治理、合規稽核、零信任架構與資安事件應變（CISSP / ISO 27001 / NIST）。",
    ),
    "3_數據與人工智慧 (Data/AI)": (
        "數據與 AI 探索者",
        "聚焦資料管線建置、統計分析、機器學習建模與商業決策洞察（Python / SQL / ML）。",
    ),
    "4_雲端與基礎架構 (Cloud/Infra)": (
        "雲端架構領航者",
        "聚焦雲端平台架構、基礎設施即程式碼（IaC）、容器編排與高可用維運（AWS / K8s / Terraform）。",
    ),
    "5_軟體工程與開發 (Software Dev)": (
        "全端系統架構師",
        "聚焦應用程式設計、後端 API、系統架構、自動化測試與 CI/CD 工程實踐。",
    ),
    "6_IT支援與系統維運 (IT Support/Ops)": (
        "系統維運守護者",
        "聚焦企業系統穩定維運、監控可觀測性、故障排除與 IT 服務管理（Linux / ITIL）。",
    ),
}

OFFLINE_REDUNDANT_LEADS = (
    "已勾選客觀認證",
    "已勾選能力條件",
    "已命中首選家族高權重特徵",
)


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _sanitize_text(text: str) -> str:
    s = str(text or "")
    s = "".join(ch for ch in s if ord(ch) <= 0xFFFF and (ch >= " " or ch in "\n\t"))
    return s.replace("\t", "  ")


def _strip_md_inline(text: str) -> str:
    s = _sanitize_text(text)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"__([^_]+)__", r"\1", s)
    s = s.replace("--", "—")
    return s.strip()


def _find_cjk_fonts() -> Tuple[Optional[str], Optional[str]]:
    win_reg = [
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\mingliu.ttc",
        r"C:\Windows\Fonts\kaiu.ttf",
    ]
    win_bold = [
        r"C:\Windows\Fonts\msjhbd.ttc",
        r"C:\Windows\Fonts\msjh.ttc",
    ]
    for fp in win_reg:
        if os.path.exists(fp):
            bfp = next((b for b in win_bold if os.path.exists(b)), fp)
            return fp, bfp

    mac_candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for fp in mac_candidates:
        if os.path.exists(fp):
            return fp, fp

    linux_roots = ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts")]
    found_reg: Optional[str] = None
    found_bold: Optional[str] = None
    for root in linux_roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                low = fn.lower()
                if not low.endswith((".ttc", ".ttf", ".otf")):
                    continue
                if any(k in low for k in ("notosanscjk", "notosanstc", "noto-sans-cjk", "wqy", "droidsansfallback")):
                    full_p = os.path.join(dirpath, fn)
                    if "bold" in low and not found_bold:
                        found_bold = full_p
                    elif "regular" in low and not found_reg:
                        found_reg = full_p
                    elif not found_reg:
                        found_reg = full_p
    if found_reg:
        return found_reg, (found_bold or found_reg)
    return None, None


def _short_family_name(raw_fam: str) -> str:
    s = re.sub(r"^\d+_", "", str(raw_fam or ""))
    return s.split(" (", 1)[0].strip() or str(raw_fam or "")


def _clean_feat_name(raw: str) -> str:
    return re.sub(r"^(?:skill:|cert_std:|cert_|std_)", "", str(raw or "")).strip()


def _wrap_cjk_text(pdf: Any, text: str, max_w: float) -> str:
    """
    中英混排字寬斷行器：
    - 英文單字、金額（$24,000）、等式（n=1091）視為不可拆分單元
    - 扣除 fpdf2 multi_cell 左右 c_margin 內距，並避免行首出現孤立標點
    """
    c_margin = float(getattr(pdf, "c_margin", 1.0))
    safe_w = max(10.0, max_w - 2.0 * c_margin - 1.4)
    token_re = re.compile(r"[A-Za-z0-9_+#./$%,=-]+|\s+|.")
    no_line_start = set("、，。；：！？）】》」』～,%")
    out_lines: List[str] = []

    for para in _sanitize_text(text).split("\n"):
        if not para:
            out_lines.append("")
            continue
        tokens = token_re.findall(para)
        cur = ""
        for tok in tokens:
            if not cur and tok.isspace():
                continue
            cand = cur + tok
            if pdf.get_string_width(cand) <= safe_w:
                cur = cand
            else:
                if cur.strip():
                    if tok in no_line_start and pdf.get_string_width(cand) <= safe_w + 1.2:
                        out_lines.append(cand.rstrip())
                        cur = ""
                        continue
                    out_lines.append(cur.rstrip())
                cur = tok.lstrip()
                if pdf.get_string_width(cur) > safe_w:
                    buf = ""
                    for ch in cur:
                        if pdf.get_string_width(buf + ch) <= safe_w:
                            buf += ch
                        else:
                            if buf:
                                out_lines.append(buf)
                            buf = ch
                    cur = buf
        if cur.strip() or not out_lines:
            out_lines.append(cur.rstrip())
    return "\n".join(out_lines)


def _parse_advice_sections(advice_content: str, is_offline: bool) -> Tuple[List[Dict], Optional[str]]:
    sections: List[Dict] = []
    cur_sec: Dict = {"heading": None, "items": []}
    routing_note: Optional[str] = None

    for raw_line in str(advice_content or "").splitlines():
        line = raw_line.strip()
        if not line or line == "---":
            continue

        # 擷取雲端備援路由說明，改為底部小字註腳
        if "備援路由說明" in line:
            routing_note = _strip_md_inline(re.sub(r"^[-*•\s]+", "", line).strip("* "))
            continue

        m_h = re.match(r"^#{2,4}\s+(.+)$", line)
        if m_h:
            if cur_sec["heading"] or cur_sec["items"]:
                sections.append(cur_sec)
            cur_sec = {"heading": _strip_md_inline(m_h.group(1)), "items": []}
            continue

        m_b = re.match(r"^[-*•]\s+(.+)$", line)
        if m_b:
            item_raw = m_b.group(1).strip()
            m_lead = re.match(r"^\*\*([^*]+)\*\*\s*([：:])\s*(.*)$", item_raw)
            if m_lead:
                lead_title = _strip_md_inline(m_lead.group(1))
                lead_body = _strip_md_inline(m_lead.group(3))
                if is_offline and any(lead_title.startswith(k) for k in OFFLINE_REDUNDANT_LEADS):
                    continue
                cur_sec["items"].append(("bullet_lead", lead_title, lead_body))
            else:
                cur_sec["items"].append(("bullet", "", _strip_md_inline(item_raw)))
            continue

        cur_sec["items"].append(("para", "", _strip_md_inline(line)))

    if cur_sec["heading"] or cur_sec["items"]:
        sections.append(cur_sec)
    return sections, routing_note


def _fmt_usd(val: Any) -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
        if f != f:  # NaN
            return "—"
        return f"${f:,.0f}"
    except Exception:
        return "—"


def _get_dual_top3(
    fam_name: str,
    df_prevalence: Any,
    df_weights: Any,
    user_norm_set: set,
) -> Tuple[List[str], List[str]]:
    prev_list: List[str] = []
    if df_prevalence is not None and not getattr(df_prevalence, "empty", True):
        sub_p = df_prevalence[
            (df_prevalence["job_family"] == fam_name)
            & (df_prevalence["feature_type"] == "skill")
        ].head(3)
        for _, r in sub_p.iterrows():
            nm = _clean_feat_name(r["feature_name"])
            pct = float(r["prevalence_pct"])
            mark = " [已具備]" if nm.lower() in user_norm_set else ""
            prev_list.append(f"{nm} ({pct:.1f}%){mark}")

    wt_list: List[str] = []
    if df_weights is not None and not getattr(df_weights, "empty", True):
        sub_w = df_weights[df_weights["job_family"] == fam_name].head(3)
        for _, r in sub_w.iterrows():
            nm = _clean_feat_name(r["feature"])
            wt = float(r["weight"])
            mark = " [已具備]" if nm.lower() in user_norm_set else ""
            wt_list.append(f"{nm} (+{wt:.2f}){mark}")

    return prev_list, wt_list


def build_diagnosis_pdf(
    best_fam: str,
    best_prob: float,
    rankings: List[Dict],
    used_certs: List[str],
    used_skills: List[str],
    top_features_by_family: Dict[str, List[Dict]],
    salary_summary: Optional[Dict],
    advice_content: str,
    mode_label: str,
    avatar_path: Optional[str] = None,
    df_prevalence: Any = None,
    df_weights: Any = None,
    df_cert_weights: Any = None,
    df_ridge: Any = None,
    df_6g_sal: Any = None,
    cert_sal_map: Optional[Dict[str, Dict]] = None,
    skill_sal_map: Optional[Dict[str, Dict]] = None,
    family_meta: Optional[Dict[str, Dict[str, str]]] = None,
) -> Optional[bytes]:
    """
    產出顧問級 2 頁綜合職涯診斷 PDF 報告並回傳 bytes。
    向下相容既有參數介面；若缺少 fpdf2 或中文字型，安全回傳 None。
    """
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    reg_font, bold_font = _find_cjk_fonts()
    if not reg_font:
        return None

    accent_light_hex, accent_dark_hex = FAMILY_ACCENT_PALETTE.get(str(best_fam), ("#38BDF8", "#0284C7"))
    acc_l = _hex_to_rgb(accent_light_hex)
    acc_d = _hex_to_rgb(accent_dark_hex)
    navy = (11, 17, 32)
    slate_900 = (15, 23, 42)
    slate_700 = (51, 65, 85)
    slate_500 = (100, 116, 139)
    border_col = (203, 213, 225)
    soft_bg = (248, 250, 252)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    short_best = _short_family_name(best_fam)
    sec_fam = str(rankings[1].get("job_family", "")) if len(rankings) >= 2 else ""
    sec_prob = float(rankings[1].get("probability", 0.0)) * 100.0 if len(rankings) >= 2 else 0.0
    short_sec = _short_family_name(sec_fam) if sec_fam else ""

    class DiagnosisPDF(FPDF):
        def header(self) -> None:
            if self.page_no() > 1:
                self.set_fill_color(*navy)
                self.rect(0, 0, 210, 12.5, style="F")
                self.set_fill_color(*acc_l)
                self.rect(0, 0, 4.0, 12.5, style="F")
                self.set_xy(14, 3.6)
                self.set_font("CJK", "B", 8.8)
                self.set_text_color(248, 250, 252)
                self.cell(125, 5.0, f"IT 職務家族適配度綜合診斷報告｜{short_best}（{best_prob:.1f}%）", align="L")
                self.set_font("CJK", "", 7.6)
                self.set_text_color(148, 163, 184)
                self.cell(57, 5.0, ts, align="R")
                self.set_y(16.5)

        def footer(self) -> None:
            self.set_y(-11.5)
            self.set_draw_color(*border_col)
            self.set_line_width(0.22)
            self.line(14, self.get_y(), 196, self.get_y())
            self.ln(1.6)
            self.set_font("CJK", "", 7.2)
            self.set_text_color(*slate_500)
            self.cell(
                142,
                4.5,
                "IT 職務家族適配度預測與 AI 職涯建議系統（KDD × MLOps）｜僅供個人職涯規劃參考",
                align="L",
            )
            self.cell(40, 4.5, f"第 {self.page_no()} / {{nb}} 頁", align="R")

    pdf = DiagnosisPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=14.5)
    pdf.set_margins(14, 16.5, 14)

    try:
        pdf.add_font("CJK", "", reg_font)
        pdf.add_font("CJK", "B", bold_font or reg_font)
    except Exception:
        return None

    # 拆開專業證照與管理標準／框架
    cert_only = [_clean_feat_name(c) for c in (used_certs or []) if str(c).startswith("cert_")]
    std_only = [_clean_feat_name(c) for c in (used_certs or []) if not str(c).startswith("cert_")]
    cert_str = "、".join(cert_only) if cert_only else "未勾選"
    std_str = "、".join(std_only) if std_only else "未勾選"
    skills_str = "、".join(used_skills) if used_skills else "未勾選"
    user_norm_set = {x.lower() for x in (cert_only + std_only + list(used_skills or []))}

    extra_noise = {"civil engineering", "cash handling", "cnc programming", "retail experience"}
    clean_tf = {
        k: [
            it for it in v
            if _clean_feat_name(it.get("name", it.get("feature", ""))).lower() not in extra_noise
        ]
        for k, v in (top_features_by_family or {}).items()
    }
    matched_top, missing_top = analyze_top_feature_alignment(
        selected_certs_stds=used_certs or [],
        selected_skills=used_skills or [],
        top_family_name=best_fam,
        top_features_by_family=clean_tf,
        top_n=10,
    )

    # ==========================================================
    # 第 1 頁表頭與主視覺雙欄（維持原高質感設計）
    # ==========================================================
    pdf.add_page()
    pdf.set_fill_color(*navy)
    pdf.rect(0, 0, 210, 23, style="F")
    pdf.set_fill_color(*acc_l)
    pdf.rect(0, 0, 4.0, 23, style="F")

    pdf.set_xy(14, 4.5)
    pdf.set_font("CJK", "B", 14.0)
    pdf.set_text_color(248, 250, 252)
    pdf.cell(122, 7.0, "IT 職務家族適配度綜合診斷報告", align="L")

    pdf.set_xy(14, 12.8)
    pdf.set_font("CJK", "", 7.8)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(122, 4.8, "IT 職務家族適配度預測與 AI 職涯建議系統（LinearSVC + Calibrated, n = 72,700）", align="L")

    pdf.set_xy(136, 5.2)
    pdf.set_font("CJK", "", 7.6)
    pdf.set_text_color(203, 213, 225)
    pdf.cell(60, 4.5, f"產出時間：{ts}", align="R")
    pdf.set_xy(136, 11.2)
    pdf.set_text_color(*acc_l)
    pdf.cell(60, 4.5, _sanitize_text(f"分析模式：{mode_label}")[:34], align="R")

    hero_y = 26.5
    card_h = 88.0
    left_x, left_w = 14.0, 58.0
    right_x, right_w = 76.5, 119.5

    # 左欄：3:4 角色圖卡
    pdf.set_fill_color(*soft_bg)
    pdf.set_draw_color(*border_col)
    pdf.set_line_width(0.28)
    pdf.rect(left_x, hero_y, left_w, card_h, style="DF")

    pdf.set_fill_color(*navy)
    pdf.rect(left_x, hero_y, left_w, 8.2, style="F")
    pdf.set_fill_color(*acc_l)
    pdf.rect(left_x, hero_y, 2.0, 8.2, style="F")
    pdf.set_xy(left_x + 3.5, hero_y + 1.6)
    pdf.set_font("CJK", "B", 7.6)
    pdf.set_text_color(*acc_l)
    pdf.cell(32, 4.8, "專屬職涯適配結果", align="L")
    pdf.set_font("CJK", "B", 8.4)
    pdf.set_text_color(248, 250, 252)
    pdf.cell(20.5, 4.8, f"{best_prob:.1f}%", align="R")

    img_w, img_h = 52.5, 70.0
    img_x = left_x + (left_w - img_w) / 2.0
    img_y = hero_y + 9.4
    if avatar_path and os.path.exists(avatar_path):
        try:
            pdf.image(avatar_path, x=img_x, y=img_y, w=img_w, h=img_h)
        except Exception:
            pass

    if sec_fam:
        pdf.set_fill_color(241, 245, 249)
        pdf.rect(left_x + 2.0, hero_y + card_h - 7.8, left_w - 4.0, 6.2, style="F")
        pdf.set_xy(left_x + 3.5, hero_y + card_h - 7.0)
        pdf.set_font("CJK", "", 7.2)
        pdf.set_text_color(*slate_700)
        pdf.cell(38, 4.5, f"次要候選：{short_sec}", align="L")
        pdf.set_font("CJK", "B", 7.4)
        pdf.set_text_color(*slate_900)
        pdf.cell(13, 4.5, f"{sec_prob:.1f}%", align="R")

    # 右欄頂部：3 張 KPI 卡
    gap_pct = (
        (float(rankings[0].get("probability", 0.0)) - float(rankings[1].get("probability", 0.0))) * 100.0
        if len(rankings) >= 2
        else best_prob
    )
    sig_txt = "高度集中｜主軸明確" if gap_pct >= 20.0 else ("中度聚焦｜具主導性" if gap_pct >= 10.0 else "跨領域｜混合型訊號")
    total_feats = len(used_certs or []) + len(used_skills or [])
    kpi_specs = [
        ("首選職務家族", short_best, f"主適配度 {best_prob:.2f}%"),
        ("領先次選差距", f"+{gap_pct:.2f}%", sig_txt),
        ("本次納入特徵", f"共 {total_feats} 項", f"認證 {len(used_certs or [])} / 技能 {len(used_skills or [])}"),
    ]
    kpi_gap = 2.8
    kpi_w = (right_w - 2 * kpi_gap) / 3.0
    kpi_h = 20.5

    for idx_k, (k_lbl, k_val, k_sub) in enumerate(kpi_specs):
        kx = right_x + idx_k * (kpi_w + kpi_gap)
        pdf.set_fill_color(*soft_bg)
        pdf.set_draw_color(*border_col)
        pdf.rect(kx, hero_y, kpi_w, kpi_h, style="DF")
        pdf.set_fill_color(*(acc_d if idx_k == 0 else (100, 116, 139)))
        pdf.rect(kx, hero_y, kpi_w, 1.3, style="F")
        pdf.set_xy(kx + 2.5, hero_y + 2.4)
        pdf.set_font("CJK", "", 7.2)
        pdf.set_text_color(*slate_500)
        pdf.cell(kpi_w - 5, 4.0, k_lbl, align="L")
        pdf.set_xy(kx + 2.5, hero_y + 7.2)
        pdf.set_font("CJK", "B", 9.6)
        pdf.set_text_color(*(acc_d if idx_k == 0 else slate_900))
        pdf.cell(kpi_w - 5, 5.4, k_val, align="L")
        pdf.set_xy(kx + 2.5, hero_y + 13.8)
        pdf.set_font("CJK", "", 7.0)
        pdf.set_text_color(*slate_700)
        pdf.cell(kpi_w - 5, 4.0, k_sub, align="L")

    # 右欄下方：6 大職務家族機率橫條圖
    chart_y = hero_y + kpi_h + 3.0
    chart_h = card_h - kpi_h - 3.0
    pdf.set_fill_color(255, 255, 255)
    pdf.set_draw_color(*border_col)
    pdf.rect(right_x, chart_y, right_w, chart_h, style="DF")
    pdf.set_xy(right_x + 4, chart_y + 2.8)
    pdf.set_font("CJK", "B", 9.0)
    pdf.set_text_color(*slate_900)
    pdf.cell(right_w - 8, 5.0, "6 大職務家族適配機率分布（%）", align="L")

    bar_x = right_x + 4.2
    bar_w = right_w - 8.4
    row_start_y = chart_y + 10.0
    row_step = 8.6
    for idx_r, item in enumerate((rankings or [])[:6]):
        ry = row_start_y + idx_r * row_step
        fam_label = _sanitize_text(str(item.get("job_family", "")))
        prob_val = max(0.0, min(100.0, float(item.get("probability", 0.0)) * 100.0))
        pdf.set_xy(bar_x, ry)
        pdf.set_font("CJK", "B" if idx_r == 0 else "", 7.8)
        pdf.set_text_color(*(slate_900 if idx_r == 0 else slate_700))
        pdf.cell(bar_w - 15, 3.8, fam_label, align="L")
        pdf.set_font("CJK", "B" if idx_r == 0 else "", 7.9)
        pdf.set_text_color(*(acc_d if idx_r == 0 else slate_700))
        pdf.cell(15, 3.8, f"{prob_val:.2f}%", align="R")
        track_y = ry + 4.2
        pdf.set_fill_color(226, 232, 240)
        pdf.rect(bar_x, track_y, bar_w, 2.5, style="F")
        fill_w = max(1.0, bar_w * (prob_val / 100.0)) if prob_val > 0 else 0.0
        if fill_w > 0:
            pdf.set_fill_color(*(acc_d if idx_r == 0 else (148, 163, 184)))
            pdf.rect(bar_x, track_y, fill_w, 2.5, style="F")

    # ==========================================================
    # 共用繪製輔助函式（全部改用 _wrap_cjk_text 消除英文後異常換行）
    # ==========================================================
    PAGE_BOTTOM_LIMIT = 279.0

    def _draw_section_heading(title: str) -> None:
        if pdf.get_y() > 262:
            pdf.add_page()
        y_cur = pdf.get_y()
        pdf.set_fill_color(*acc_d)
        pdf.rect(14, y_cur + 0.7, 2.0, 4.8, style="F")
        pdf.set_xy(18.5, y_cur)
        pdf.set_font("CJK", "B", 10.2)
        pdf.set_text_color(*slate_900)
        pdf.cell(174, 6.2, title, align="L")
        pdf.ln(7.2)

    def _calc_wrapped_box(body: str, inner_w: float, line_h: float = 4.35, font_size: float = 8.1) -> Tuple[str, float]:
        pdf.set_font("CJK", "", font_size)
        wrapped = _wrap_cjk_text(pdf, body, inner_w)
        actual_lines = pdf.multi_cell(inner_w, line_h, wrapped, align="L", dry_run=True, output="LINES")
        n_lines = max(1, len(actual_lines))
        return wrapped, 6.8 + n_lines * line_h + 2.8

    def _draw_info_box(
        title: str,
        body: str,
        bg_rgb: Tuple[int, int, int],
        title_rgb: Tuple[int, int, int],
        left_bar_rgb: Tuple[int, int, int],
        x: float = 14.0,
        w: float = 182.0,
        y_override: Optional[float] = None,
        forced_h: Optional[float] = None,
        advance_y: bool = True,
        font_size: float = 8.1,
        line_h: float = 4.35,
    ) -> float:
        inner_w = w - 6.8
        wrapped_body, calc_h = _calc_wrapped_box(body, inner_w, line_h=line_h, font_size=font_size)
        box_h = forced_h if forced_h is not None else calc_h

        if y_override is None:
            if pdf.get_y() + box_h > PAGE_BOTTOM_LIMIT:
                pdf.add_page()
            start_y = pdf.get_y()
        else:
            start_y = y_override

        pdf.set_fill_color(*bg_rgb)
        pdf.set_draw_color(*border_col)
        pdf.set_line_width(0.25)
        pdf.rect(x, start_y, w, box_h, style="DF")
        pdf.set_fill_color(*left_bar_rgb)
        pdf.rect(x, start_y, 2.0, box_h, style="F")

        pdf.set_xy(x + 4.0, start_y + 1.8)
        pdf.set_font("CJK", "B", 8.2)
        pdf.set_text_color(*title_rgb)
        pdf.cell(inner_w, 4.4, title, align="L")

        pdf.set_xy(x + 4.0, start_y + 6.4)
        pdf.set_font("CJK", "", font_size)
        pdf.set_text_color(*slate_900)
        pdf.multi_cell(inner_w, line_h, wrapped_body, align="L")

        if advance_y:
            pdf.set_y(start_y + box_h + 2.8)
        return box_h

    # ==========================================================
    # 一、輸入條件與適配家族定位（三類輸入 ＋ 首選／次選特性並排）
    # ==========================================================
    pdf.set_y(hero_y + card_h + 4.5)
    _draw_section_heading("一、輸入條件摘要與適配家族定位")

    _draw_info_box(
        "本次輸入條件（依客觀認證與實務技能分類）",
        f"專業證照：{cert_str}\n管理標準／框架：{std_str}\n實務技能：{skills_str}",
        soft_bg,
        slate_700,
        (100, 116, 139),
    )

    best_role, best_desc = DEFAULT_FAMILY_TRAITS.get(best_fam, (short_best, "模型依輸入條件判定之主要適配職務方向。"))
    sec_role, sec_desc = DEFAULT_FAMILY_TRAITS.get(sec_fam, (short_sec or "次要方向", "具備跨界延伸潛力之次要候選方向。"))
    best_card_body = f"定位角色：{best_role}（適配機率 {best_prob:.2f}%）\n核心特性：{best_desc}"
    sec_card_body = (
        f"定位角色：{sec_role}（次要候選 {sec_prob:.2f}%）\n核心特性：{sec_desc}"
        if sec_fam
        else "本次輸入條件高度集中於單一家族，無顯著次要候選方向。"
    )

    half_gap = 3.0
    half_w = (182.0 - half_gap) / 2.0
    _, h_b = _calc_wrapped_box(best_card_body, half_w - 6.8)
    _, h_s = _calc_wrapped_box(sec_card_body, half_w - 6.8)
    pair_h = max(h_b, h_s)
    if pdf.get_y() + pair_h > PAGE_BOTTOM_LIMIT:
        pdf.add_page()
    pair_y = pdf.get_y()

    _draw_info_box(
        f"首選適配家族｜{short_best}",
        best_card_body,
        (236, 253, 245),
        (4, 120, 87),
        (16, 185, 129),
        x=14.0,
        w=half_w,
        y_override=pair_y,
        forced_h=pair_h,
        advance_y=False,
    )
    _draw_info_box(
        f"次選參考家族｜{short_sec}" if short_sec else "次選參考家族",
        sec_card_body,
        (241, 245, 249),
        (3, 105, 161),
        (2, 132, 199),
        x=14.0 + half_w + half_gap,
        w=half_w,
        y_override=pair_y,
        forced_h=pair_h,
        advance_y=False,
    )
    pdf.set_y(pair_y + pair_h + 4.5)

    # ==========================================================
    # 二、雙維度市場對照（普及率 Top-3 ＋ 權重 Top-3）與補強行動策略
    # ==========================================================
    _draw_section_heading("二、雙維度市場對照與補強行動策略")

    b_prev, b_wt = _get_dual_top3(best_fam, df_prevalence, df_weights, user_norm_set)
    s_prev, s_wt = _get_dual_top3(sec_fam, df_prevalence, df_weights, user_norm_set) if sec_fam else ([], [])

    if b_prev or b_wt:
        b_dual_body = (
            "【基本進場門檻｜普及率 Top-3】\n"
            + ("、".join(b_prev) if b_prev else "（暫無資料）")
            + "\n【差異化招牌亮點｜區辨權重 Top-3】\n"
            + ("、".join(b_wt) if b_wt else "（暫無資料）")
        )
        s_dual_body = (
            "【基本進場門檻｜普及率 Top-3】\n"
            + ("、".join(s_prev) if s_prev else "（暫無資料）")
            + "\n【差異化招牌亮點｜區辨權重 Top-3】\n"
            + ("、".join(s_wt) if s_wt else "（暫無資料）")
        )
        _, dh_b = _calc_wrapped_box(b_dual_body, half_w - 6.8, line_h=4.2, font_size=7.9)
        _, dh_s = _calc_wrapped_box(s_dual_body, half_w - 6.8, line_h=4.2, font_size=7.9)
        dual_h = max(dh_b, dh_s)
        if pdf.get_y() + dual_h > PAGE_BOTTOM_LIMIT:
            pdf.add_page()
        dual_y = pdf.get_y()

        _draw_info_box(
            f"首選家族雙維度基準｜{short_best}（標註 [已具備] 表已勾選）",
            b_dual_body,
            (255, 251, 235),
            (180, 83, 9),
            (245, 158, 11),
            x=14.0,
            w=half_w,
            y_override=dual_y,
            forced_h=dual_h,
            advance_y=False,
            font_size=7.9,
            line_h=4.2,
        )
        _draw_info_box(
            f"次選家族雙維度基準｜{short_sec}（標註 [已具備] 表已勾選）" if short_sec else "次選家族雙維度基準",
            s_dual_body,
            soft_bg,
            slate_700,
            (100, 116, 139),
            x=14.0 + half_w + half_gap,
            w=half_w,
            y_override=dual_y,
            forced_h=dual_h,
            advance_y=False,
            font_size=7.9,
            line_h=4.2,
        )
        pdf.set_y(dual_y + dual_h + 3.8)

    is_offline_mode = ("離線" in str(mode_label)) or ("離線結構化模板模式" in str(advice_content))
    sections, routing_note = _parse_advice_sections(advice_content, is_offline=is_offline_mode)

    BULLET_X = 15.8
    TEXT_X = 19.2
    TEXT_W = 196.0 - TEXT_X
    LINE_H = 4.35

    for sec in sections:
        if pdf.get_y() > 258.0:
            pdf.add_page()

        if sec["heading"]:
            y_h = pdf.get_y()
            pdf.set_fill_color(241, 245, 249)
            pdf.rect(14, y_h, 182, 5.6, style="F")
            pdf.set_fill_color(*acc_d)
            pdf.rect(14, y_h, 1.6, 5.6, style="F")
            pdf.set_xy(17.8, y_h + 0.7)
            pdf.set_font("CJK", "B", 8.6)
            pdf.set_text_color(*slate_900)
            pdf.cell(174, 4.2, sec["heading"], align="L")
            pdf.ln(6.6)

        for kind, lead, body in sec["items"]:
            pdf.set_font("CJK", "", 8.15)
            if kind == "bullet_lead":
                wrapped = _wrap_cjk_text(pdf, f"{lead}：{body}", TEXT_W - 1.5)
                est_h = max(1, len(wrapped.split("\n"))) * LINE_H + 1.5
            elif kind == "bullet":
                wrapped = _wrap_cjk_text(pdf, body, TEXT_W)
                est_h = max(1, len(wrapped.split("\n"))) * LINE_H + 1.5
            else:
                wrapped = _wrap_cjk_text(pdf, body, 180.5)
                est_h = max(1, len(wrapped.split("\n"))) * LINE_H + 1.5

            if pdf.get_y() + est_h > PAGE_BOTTOM_LIMIT:
                pdf.add_page()

            if kind in ("bullet_lead", "bullet"):
                y_item = pdf.get_y()
                pdf.set_xy(BULLET_X, y_item)
                pdf.set_font("CJK", "B", 8.3)
                pdf.set_text_color(*acc_d)
                pdf.cell(3.4, LINE_H, "•", align="L")

                pdf.set_xy(TEXT_X, y_item)
                pdf.set_font("CJK", "", 8.15)
                pdf.set_text_color(*slate_700)
                if kind == "bullet_lead" and wrapped.startswith(f"{lead}："):
                    md_wrapped = f"**{lead}**" + wrapped[len(lead):]
                    pdf.multi_cell(TEXT_W, LINE_H, md_wrapped, align="L", markdown=True)
                else:
                    pdf.multi_cell(TEXT_W, LINE_H, wrapped, align="L")
                pdf.ln(1.2)
            else:
                pdf.set_x(15.5)
                pdf.set_font("CJK", "", 8.15)
                pdf.set_text_color(*slate_700)
                pdf.multi_cell(180.5, LINE_H, wrapped, align="L")
                pdf.ln(1.2)

        pdf.ln(0.6)

    if routing_note:
        pdf.set_x(15.5)
        pdf.set_font("CJK", "", 7.2)
        pdf.set_text_color(*slate_500)
        pdf.multi_cell(180.5, 3.8, _wrap_cjk_text(pdf, f"註：{routing_note}", 180.5), align="L")
        pdf.ln(1.5)

    # ==========================================================
    # 三、美國有效年薪子集參考與補強溢價評估（統一標題 ＋ 原生向量圖表）
    # ==========================================================
    # 3-1 整理首選家族四分位區間資料
    range_rows: List[Dict[str, Any]] = []
    if df_6g_sal is not None and not getattr(df_6g_sal, "empty", True):
        sub_all = df_6g_sal[
            (df_6g_sal["職務家族(job_family)"] == best_fam)
            & (df_6g_sal["分層群組(group)"] == "整體美國有效年薪子集")
        ]
        if not sub_all.empty:
            r0 = sub_all.iloc[0]
            range_rows.append({
                "label": f"{short_best}（整體）",
                "count": int(r0["樣本數(count)"]),
                "min": float(r0["最低年薪(min_usd)"]),
                "q1": float(r0["第一分位數年薪(Q1_usd)"]),
                "med": float(r0["中位數年薪(median_usd)"]),
                "q3": float(r0["第三分位數年薪(Q3_usd)"]),
                "max": float(r0["最高年薪(max_usd)"]),
            })
        sub_cert = df_6g_sal[
            (df_6g_sal["職務家族(job_family)"] == best_fam)
            & (df_6g_sal["分層群組(group)"] == "含證照/框架")
        ]
        if not sub_cert.empty and int(sub_cert.iloc[0]["樣本數(count)"]) >= 10:
            rc = sub_cert.iloc[0]
            range_rows.append({
                "label": "含證照／框架子集",
                "count": int(rc["樣本數(count)"]),
                "min": float(rc["最低年薪(min_usd)"]),
                "q1": float(rc["第一分位數年薪(Q1_usd)"]),
                "med": float(rc["中位數年薪(median_usd)"]),
                "q3": float(rc["第三分位數年薪(Q3_usd)"]),
                "max": float(rc["最高年薪(max_usd)"]),
            })

    # 3-2 整理已具備條件年薪行情（n >= 10，取樣本數前 3）
    owned_chart_items: List[Dict[str, Any]] = []
    if cert_sal_map:
        for c_col in (used_certs or []):
            info = cert_sal_map.get(str(c_col), {})
            cnt = int(info.get("count", 0))
            if cnt >= 10 and info.get("median_usd") is not None:
                owned_chart_items.append({
                    "name": _clean_feat_name(c_col),
                    "count": cnt,
                    "med": float(info["median_usd"]),
                    "q1": info.get("q1_usd"),
                    "q3": info.get("q3_usd"),
                })
    if skill_sal_map:
        for sk in (used_skills or []):
            info = skill_sal_map.get(str(sk), {})
            cnt = int(info.get("count", 0))
            if cnt >= 10 and info.get("median_usd") is not None:
                owned_chart_items.append({
                    "name": str(sk),
                    "count": cnt,
                    "med": float(info["median_usd"]),
                    "q1": info.get("q1_usd"),
                    "q3": info.get("q3_usd"),
                })
    owned_chart_items.sort(key=lambda x: (-x["count"], -x["med"]))
    owned_chart_items = owned_chart_items[:3]

    # 3-3 整理優先補強缺口之 RidgeCV 正向估計溢價（Top-3，依金額由高到低）
    ridge_chart_items: List[Dict[str, Any]] = []
    if df_ridge is not None and not getattr(df_ridge, "empty", True) and missing_top:
        ridge_lookup: Dict[str, Tuple[float, int]] = {}
        for _, rr in df_ridge.iterrows():
            lbl = _clean_feat_name(rr.get("feature_label", "")).lower()
            coef = float(rr.get("coef_usd", 0.0))
            scnt = int(rr.get("sample_count", 0))
            if coef > 0 and scnt >= 10:
                ridge_lookup[lbl] = (coef, scnt)
        for gap_item in missing_top[:10]:
            k = _clean_feat_name(gap_item).lower()
            if k in ridge_lookup:
                coef, scnt = ridge_lookup[k]
                ridge_chart_items.append({"name": str(gap_item), "coef": coef, "count": scnt})
        ridge_chart_items.sort(key=lambda x: -x["coef"])
        ridge_chart_items = ridge_chart_items[:3]

    has_any_salary = bool(range_rows or owned_chart_items or ridge_chart_items or (isinstance(salary_summary, dict) and salary_summary.get("median_usd") is not None))
    if has_any_salary:
        range_box_h = (13.0 + len(range_rows) * 11.0 + 4.5) if range_rows else 0.0
        dual_chart_h = 44.0
        est_sec3_h = 8.0 + range_box_h + (3.0 if range_box_h else 0.0) + dual_chart_h + 18.0
        if pdf.get_y() > 40.0 and (pdf.get_y() + est_sec3_h > PAGE_BOTTOM_LIMIT):
            pdf.add_page()
        else:
            pdf.ln(1.5)

        _draw_section_heading("三、美國有效年薪子集參考與補強溢價評估（僅供國際市場對照）")

        # --- 上層全寬向量圖：首選家族四分位區間圖（類盒鬚圖） ---
        if range_rows:
            ry0 = pdf.get_y()
            pdf.set_fill_color(255, 255, 255)
            pdf.set_draw_color(*border_col)
            pdf.set_line_width(0.25)
            pdf.rect(14.0, ry0, 182.0, range_box_h, style="DF")
            pdf.set_fill_color(2, 132, 199)
            pdf.rect(14.0, ry0, 2.0, range_box_h, style="F")

            pdf.set_xy(18.0, ry0 + 2.0)
            pdf.set_font("CJK", "B", 8.2)
            pdf.set_text_color(3, 105, 161)
            pdf.cell(174.0, 4.4, "首選家族年薪四分位區間對比（USD｜細線 Min~Max、深藍條 Q1~Q3、橘標 中位數）", align="L")

            max_val_raw = max(r["max"] for r in range_rows)
            axis_max = max(250000.0, (int(max_val_raw // 50000) + 1) * 50000.0)
            track_x = 55.0
            track_w = 84.0

            def _to_x(v: float) -> float:
                ratio = max(0.0, min(1.0, v / axis_max))
                return track_x + ratio * track_w

            for idx_rr, rr in enumerate(range_rows):
                row_y = ry0 + 8.5 + idx_rr * 11.0
                mid_y = row_y + 4.0

                # 左側群組名稱
                pdf.set_xy(18.0, row_y + 1.4)
                pdf.set_font("CJK", "B" if idx_rr == 0 else "", 7.6)
                pdf.set_text_color(*slate_900)
                pdf.cell(35.0, 4.5, rr["label"][:14], align="L")

                # 淺灰底軌
                pdf.set_fill_color(241, 245, 249)
                pdf.rect(track_x, mid_y - 0.8, track_w, 1.6, style="F")

                # Min ~ Max 細線與端點短線
                x_min = _to_x(rr["min"])
                x_max = _to_x(rr["max"])
                pdf.set_draw_color(100, 116, 139)
                pdf.set_line_width(0.45)
                pdf.line(x_min, mid_y, x_max, mid_y)
                pdf.line(x_min, mid_y - 1.5, x_min, mid_y + 1.5)
                pdf.line(x_max, mid_y - 1.5, x_max, mid_y + 1.5)

                # Q1 ~ Q3 實心箱體
                x_q1 = _to_x(rr["q1"])
                x_q3 = _to_x(rr["q3"])
                box_w = max(1.5, x_q3 - x_q1)
                pdf.set_fill_color(*( (2, 132, 199) if idx_rr == 0 else (56, 189, 248) ))
                pdf.rect(x_q1, mid_y - 2.1, box_w, 4.2, style="F")

                # 中位數橘色豎標
                x_med = _to_x(rr["med"])
                pdf.set_fill_color(245, 158, 11)
                pdf.rect(x_med - 0.55, mid_y - 2.9, 1.1, 5.8, style="F")

                # 右側精準摘要數字
                pdf.set_xy(141.0, row_y + 0.3)
                pdf.set_font("CJK", "B", 7.8)
                pdf.set_text_color(*slate_900)
                pdf.cell(52.0, 3.8, f"中位數 {_fmt_usd(rr['med'])} (n={rr['count']:,})", align="R")

                pdf.set_xy(141.0, row_y + 4.3)
                pdf.set_font("CJK", "", 6.7)
                pdf.set_text_color(*slate_500)
                pdf.cell(52.0, 3.6, f"Q1 {_fmt_usd(rr['q1'])} ~ Q3 {_fmt_usd(rr['q3'])}", align="R")

            # 底部簡易刻度軸
            ax_y = ry0 + range_box_h - 4.5
            pdf.set_font("CJK", "", 6.6)
            pdf.set_text_color(*slate_500)
            pdf.set_xy(track_x - 3.0, ax_y)
            pdf.cell(16.0, 3.5, "$0", align="L")
            pdf.set_xy(track_x + track_w / 2.0 - 10.0, ax_y)
            pdf.cell(20.0, 3.5, f"${int(axis_max / 2000):,}k", align="C")
            pdf.set_xy(track_x + track_w - 16.0, ax_y)
            pdf.cell(18.0, 3.5, f"${int(axis_max / 1000):,}k", align="R")

            pdf.set_y(ry0 + range_box_h + 3.0)

        # --- 下層左右雙欄向量橫條圖（已具備條件行情 vs. 補強項目 RidgeCV 正向溢價） ---
        if pdf.get_y() + dual_chart_h > PAGE_BOTTOM_LIMIT:
            pdf.add_page()
        dy0 = pdf.get_y()

        # 左欄：已具備條件年薪中位數
        pdf.set_fill_color(*soft_bg)
        pdf.set_draw_color(*border_col)
        pdf.set_line_width(0.25)
        pdf.rect(14.0, dy0, half_w, dual_chart_h, style="DF")
        pdf.set_fill_color(2, 132, 199)
        pdf.rect(14.0, dy0, 2.0, dual_chart_h, style="F")
        pdf.set_xy(18.0, dy0 + 2.0)
        pdf.set_font("CJK", "B", 8.0)
        pdf.set_text_color(3, 105, 161)
        pdf.cell(half_w - 6.0, 4.4, "已具備條件年薪中位數（n >= 10 精選）", align="L")

        if owned_chart_items:
            max_med = max(it["med"] for it in owned_chart_items) or 1.0
            bar_w_l = half_w - 8.0
            for idx_o, it in enumerate(owned_chart_items):
                oy = dy0 + 8.2 + idx_o * 11.4
                pdf.set_xy(18.0, oy)
                pdf.set_font("CJK", "B", 7.5)
                pdf.set_text_color(*slate_900)
                pdf.cell(bar_w_l - 24.0, 3.8, _sanitize_text(it["name"])[:24], align="L")
                pdf.set_text_color(3, 105, 161)
                pdf.cell(24.0, 3.8, _fmt_usd(it["med"]), align="R")

                pdf.set_fill_color(226, 232, 240)
                pdf.rect(18.0, oy + 4.1, bar_w_l, 2.3, style="F")
                fw = max(2.0, bar_w_l * (it["med"] / max_med))
                pdf.set_fill_color(14, 165, 233)
                pdf.rect(18.0, oy + 4.1, fw, 2.3, style="F")

                pdf.set_xy(18.0, oy + 6.7)
                pdf.set_font("CJK", "", 6.5)
                pdf.set_text_color(*slate_500)
                pdf.cell(bar_w_l, 3.2, f"Q1~Q3: {_fmt_usd(it['q1'])}~{_fmt_usd(it['q3'])}  |  樣本 n={it['count']:,}", align="L")
        else:
            pdf.set_xy(18.0, dy0 + 14.0)
            pdf.set_font("CJK", "", 7.6)
            pdf.set_text_color(*slate_500)
            pdf.multi_cell(half_w - 8.0, 4.2, "目前勾選條件於美國有效年薪子集中尚無達 n >= 10 之單項樣本。", align="L")

        # 右欄：優先補強項目 RidgeCV 正向估計溢價
        rx0 = 14.0 + half_w + half_gap
        pdf.set_fill_color(236, 253, 245)
        pdf.set_draw_color(*border_col)
        pdf.rect(rx0, dy0, half_w, dual_chart_h, style="DF")
        pdf.set_fill_color(16, 185, 129)
        pdf.rect(rx0, dy0, 2.0, dual_chart_h, style="F")
        pdf.set_xy(rx0 + 4.0, dy0 + 2.0)
        pdf.set_font("CJK", "B", 8.0)
        pdf.set_text_color(4, 120, 87)
        pdf.cell(half_w - 6.0, 4.4, "優先補強項目 RidgeCV 正向估計溢價", align="L")

        if ridge_chart_items:
            max_coef = max(it["coef"] for it in ridge_chart_items) or 1.0
            bar_w_r = half_w - 8.0
            for idx_g, it in enumerate(ridge_chart_items):
                gy = dy0 + 8.2 + idx_g * 11.4
                pdf.set_xy(rx0 + 4.0, gy)
                pdf.set_font("CJK", "B", 7.5)
                pdf.set_text_color(*slate_900)
                pdf.cell(bar_w_r - 24.0, 3.8, _sanitize_text(it["name"])[:24], align="L")
                pdf.set_text_color(4, 120, 87)
                pdf.cell(24.0, 3.8, f"+${it['coef']:,.0f}", align="R")

                pdf.set_fill_color(209, 250, 229)
                pdf.rect(rx0 + 4.0, gy + 4.1, bar_w_r, 2.3, style="F")
                fw = max(2.0, bar_w_r * (it["coef"] / max_coef))
                pdf.set_fill_color(16, 185, 129)
                pdf.rect(rx0 + 4.0, gy + 4.1, fw, 2.3, style="F")

                pdf.set_xy(rx0 + 4.0, gy + 6.7)
                pdf.set_font("CJK", "", 6.5)
                pdf.set_text_color(*slate_500)
                pdf.cell(bar_w_r, 3.2, f"控制職務家族後邊際相關  |  樣本 n={it['count']:,}", align="L")
        else:
            pdf.set_xy(rx0 + 4.0, dy0 + 13.0)
            pdf.set_font("CJK", "", 7.6)
            pdf.set_text_color(*slate_500)
            pdf.multi_cell(
                half_w - 8.0,
                4.2,
                _wrap_cjk_text(
                    pdf,
                    "目前優先分類缺口於 RidgeCV 迴歸中未見顯著獨立正向溢價（或樣本 n < 10），建議以提升面試錄取率與職能完整度為主。",
                    half_w - 8.0,
                ),
                align="L",
            )

        pdf.set_y(dy0 + dual_chart_h + 3.0)

        # --- 最底部：統計邊界與研究範圍聲明 ---
        _draw_info_box(
            "統計邊界與研究範圍聲明",
            "本區數據取自 2024 年美國招募市場快照（有效年薪子集 n = 7,635），僅反映統計相關性而非因果關係（RidgeCV 5-Fold CV MAE 約 $24,000 USD），且受職級與地區結構影響，不直接等同台灣薪資水準。",
            soft_bg,
            slate_700,
            (100, 116, 139),
            font_size=7.6,
            line_h=4.0,
        )
    out = pdf.output()
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")
