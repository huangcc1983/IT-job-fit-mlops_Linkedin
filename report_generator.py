"""
純 Python 綜合 PDF 診斷報告生成模組（零 Streamlit 依賴）。
採用「深午夜藍表頭 ＋ 潔淨淺色內頁」緊湊自適應版面：
- 全面強制靠左對齊（align="L"），消除中英混排字距拉裂
- 條列採懸掛縮排與粗體前導，折行左緣切齊
- 智慧章節分頁保護：離線模式收斂為精緻 1 頁 One-Pager；雲端長文自動平衡 2 頁配重，避免年薪框成為孤兒頁
"""

from __future__ import annotations

from datetime import datetime
import os
import re
from typing import Dict, List, Optional, Tuple

from llm_advisor import analyze_top_feature_alignment

FAMILY_ACCENT_PALETTE: Dict[str, Tuple[str, str]] = {
    "1_專案與產品管理 (PM/Agile)": ("#FBBF24", "#B45309"),
    "2_資訊安全與合規 (InfoSec)": ("#FB7185", "#BE123C"),
    "3_數據與人工智慧 (Data/AI)": ("#A78BFA", "#6D28D9"),
    "4_雲端與基礎架構 (Cloud/Infra)": ("#38BDF8", "#0284C7"),
    "5_軟體工程與開發 (Software Dev)": ("#34D399", "#047857"),
    "6_IT支援與系統維運 (IT Support/Ops)": ("#2DD4BF", "#0F766E"),
}

# 離線模板中與第 1 節色卡完全重複的條列關鍵字（於 PDF 自動濾除，減少冗餘）
OFFLINE_REDUNDANT_LEADS = (
    "已勾選客觀認證",
    "已勾選能力條件",
    "已命中首選家族高權重特徵",
)


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _sanitize_text(text: str) -> str:
    """移除不支援的彩色 Emoji（> U+FFFF）與控制字元，避免 PDF 出現方塊亂碼。"""
    s = str(text or "")
    s = "".join(ch for ch in s if ord(ch) <= 0xFFFF and (ch >= " " or ch in "\n\t"))
    return s.replace("\t", "  ")


def _strip_md_inline(text: str) -> str:
    """去除行內 Markdown 反引號與粗體符號，並避免雙底線／雙連字號誤觸 fpdf2 markdown 解析。"""
    s = _sanitize_text(text)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"__([^_]+)__", r"\1", s)
    s = s.replace("--", "—")
    return s.strip()


def _find_cjk_fonts() -> Tuple[Optional[str], Optional[str]]:
    """跨平台偵測繁體中文字型（Windows 微軟正黑體 / macOS PingFang / Linux Noto CJK）。"""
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


def _parse_advice_sections(advice_content: str, is_offline: bool) -> List[Dict]:
    """將 Markdown 建議解析為結構化章節清單，供版面高度預估與防孤兒分頁使用。"""
    sections: List[Dict] = []
    cur_sec: Dict = {"heading": None, "items": []}

    for raw_line in str(advice_content or "").splitlines():
        line = raw_line.strip()
        if not line or line == "---":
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
                clean_item = _strip_md_inline(item_raw)
                cur_sec["items"].append(("bullet", "", clean_item))
            continue

        cur_sec["items"].append(("para", "", _strip_md_inline(line)))

    if cur_sec["heading"] or cur_sec["items"]:
        sections.append(cur_sec)
    return sections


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
) -> Optional[bytes]:
    """
    產出緊湊自適應綜合職涯診斷 PDF 報告並回傳 bytes。
    若執行環境缺少 fpdf2 或中文字型，安全回傳 None 供呼叫端退避。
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

    clean_certs = [re.sub(r"^(?:cert_std:|cert_|std_)", "", str(c)) for c in (used_certs or [])]
    certs_str = "、".join(clean_certs) if clean_certs else "未勾選"
    skills_str = "、".join(used_skills) if used_skills else "未勾選"

    extra_noise = {"civil engineering", "cash handling", "cnc programming", "retail experience"}
    clean_tf = {
        k: [
            it for it in v
            if str(it.get("name", it.get("feature", ""))).replace("skill:", "").strip().lower() not in extra_noise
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
    matched_str = "、".join(matched_top) if matched_top else "尚未命中首選家族 Top-10 高權重特徵"
    missing_str = "、".join(missing_top[:6]) if missing_top else "已涵蓋主要高權重特徵，建議依目標 JD 深化"

    # ==========================================================
    # 第 1 頁起始：精簡深藍橫幅（23mm）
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

    # ==========================================================
    # 主視覺雙欄（y = 26.5mm，高度 88mm，左右完全齊平）
    # ==========================================================
    hero_y = 26.5
    card_h = 88.0
    left_x, left_w = 14.0, 58.0
    right_x, right_w = 76.5, 119.5

    # --- 左欄：3:4 角色圖卡 ---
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

    # 嚴格 3:4 角色圖（52.5 x 70.0 mm）
    img_w, img_h = 52.5, 70.0
    img_x = left_x + (left_w - img_w) / 2.0
    img_y = hero_y + 9.4
    if avatar_path and os.path.exists(avatar_path):
        try:
            pdf.image(avatar_path, x=img_x, y=img_y, w=img_w, h=img_h)
        except Exception:
            pdf.set_xy(left_x + 4, img_y + 30)
            pdf.set_font("CJK", "", 8.0)
            pdf.set_text_color(*slate_500)
            pdf.cell(left_w - 8, 5, "（角色圖卡載入略過）", align="C")

    if len(rankings) >= 2:
        sec_name = _short_family_name(rankings[1].get("job_family", ""))
        sec_pct = float(rankings[1].get("probability", 0.0)) * 100.0
        pdf.set_fill_color(241, 245, 249)
        pdf.rect(left_x + 2.0, hero_y + card_h - 7.8, left_w - 4.0, 6.2, style="F")
        pdf.set_xy(left_x + 3.5, hero_y + card_h - 7.0)
        pdf.set_font("CJK", "", 7.2)
        pdf.set_text_color(*slate_700)
        pdf.cell(38, 4.5, f"次要候選：{sec_name}", align="L")
        pdf.set_font("CJK", "B", 7.4)
        pdf.set_text_color(*slate_900)
        pdf.cell(13, 4.5, f"{sec_pct:.1f}%", align="R")

    # --- 右欄頂部：3 張精簡 KPI 卡（高 20.5mm） ---
    gap_pct = (
        (float(rankings[0].get("probability", 0.0)) - float(rankings[1].get("probability", 0.0))) * 100.0
        if len(rankings) >= 2
        else best_prob
    )
    if gap_pct >= 20.0:
        sig_txt = "高度集中｜主軸明確"
    elif gap_pct >= 10.0:
        sig_txt = "中度聚焦｜具主導性"
    else:
        sig_txt = "跨領域｜混合型訊號"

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

    # --- 右欄下方：6 大職務家族機率橫條圖（高 64.5mm） ---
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
    # 共用區塊繪製輔助函式（全面 align="L" 消除分散對齊拉裂）
    # ==========================================================
    PAGE_BOTTOM_LIMIT = 279.0

    def _draw_section_heading(title: str) -> None:
        if pdf.get_y() > 266:
            pdf.add_page()
        y_cur = pdf.get_y()
        pdf.set_fill_color(*acc_d)
        pdf.rect(14, y_cur + 0.7, 2.0, 4.8, style="F")
        pdf.set_xy(18.5, y_cur)
        pdf.set_font("CJK", "B", 10.2)
        pdf.set_text_color(*slate_900)
        pdf.cell(174, 6.2, title, align="L")
        pdf.ln(7.2)

    def _calc_box_height(body_clean: str, inner_w: float, line_h: float = 4.4) -> float:
        pdf.set_font("CJK", "", 8.2)
        lines_est = pdf.multi_cell(inner_w, line_h, body_clean, align="L", dry_run=True, output="LINES")
        return 6.8 + max(1, len(lines_est)) * line_h + 2.4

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
    ) -> float:
        body_clean = _sanitize_text(body)
        inner_w = w - 6.8
        box_h = forced_h if forced_h is not None else _calc_box_height(body_clean, inner_w)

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
        pdf.set_font("CJK", "", 8.2)
        pdf.set_text_color(*slate_900)
        pdf.multi_cell(inner_w, 4.4, body_clean, align="L")

        if advance_y:
            pdf.set_y(start_y + box_h + 2.8)
        return box_h

    # ==========================================================
    # 一、輸入條件摘要與高權重特徵對照（命中／缺口左右並排）
    # ==========================================================
    pdf.set_y(hero_y + card_h + 4.5)
    _draw_section_heading("一、輸入條件摘要與首選家族高權重特徵對照")

    _draw_info_box(
        "已勾選輸入條件（客觀認證與實務技能）",
        f"客觀認證（證照／管理框架）：{certs_str}\n實務技能：{skills_str}",
        soft_bg,
        slate_700,
        (100, 116, 139),
    )

    half_gap = 3.0
    half_w = (182.0 - half_gap) / 2.0
    h_left = _calc_box_height(_sanitize_text(matched_str), half_w - 6.8)
    h_right = _calc_box_height(_sanitize_text(missing_str), half_w - 6.8)
    pair_h = max(h_left, h_right)
    if pdf.get_y() + pair_h > PAGE_BOTTOM_LIMIT:
        pdf.add_page()
    pair_y = pdf.get_y()

    _draw_info_box(
        "已命中首選家族高權重特徵（核心優勢）",
        matched_str,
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
        "最優先補強缺口（高權重未命中特徵）",
        missing_str,
        (255, 251, 235),
        (180, 83, 9),
        (245, 158, 11),
        x=14.0 + half_w + half_gap,
        w=half_w,
        y_override=pair_y,
        forced_h=pair_h,
        advance_y=False,
    )
    pdf.set_y(pair_y + pair_h + 4.5)

    # ==========================================================
    # 預先準備美國年薪區塊內容與高度（供防孤兒分頁計算）
    # ==========================================================
    sal_body: Optional[str] = None
    sal_box_h = 0.0
    if isinstance(salary_summary, dict) and salary_summary.get("median_usd") is not None:
        med = float(salary_summary["median_usd"])
        cnt = int(salary_summary.get("sample_count", 0))
        sal_body = (
            f"首選職務家族（{short_best}）美國有效樣本共 {cnt:,} 筆，年薪中位數約 ${med:,.0f} USD。\n"
            "統計邊界聲明：本數據取自 2024 年美國招募市場快照，僅供國際市場統計相關性參考"
            "（非因果推論，RidgeCV 迴歸 MAE 約 $24,000 USD），不直接等同台灣薪資水準。"
        )
        sal_box_h = _calc_box_height(_sanitize_text(sal_body), 182.0 - 6.8) + 4.5

    # ==========================================================
    # 二、職涯適配解析、補強與行動建議（懸掛縮排 ＋ 智慧防孤兒分頁）
    # ==========================================================
    _draw_section_heading("二、職涯適配解析、補強與行動建議")

    is_offline_mode = ("離線" in str(mode_label)) or ("離線結構化模板模式" in str(advice_content))
    sections = _parse_advice_sections(advice_content, is_offline=is_offline_mode)

    BULLET_X = 15.8
    TEXT_X = 19.2
    TEXT_W = 196.0 - TEXT_X
    LINE_H = 4.45

    def _estimate_section_height(sec: Dict) -> float:
        h = 7.4 if sec["heading"] else 0.0
        pdf.set_font("CJK", "", 8.3)
        for kind, lead, body in sec["items"]:
            if kind == "bullet_lead":
                txt_for_est = f"{lead}：{body}"
                lines = pdf.multi_cell(TEXT_W, LINE_H, txt_for_est, align="L", dry_run=True, output="LINES")
                h += max(1, len(lines)) * LINE_H + 1.5
            elif kind == "bullet":
                lines = pdf.multi_cell(TEXT_W, LINE_H, body, align="L", dry_run=True, output="LINES")
                h += max(1, len(lines)) * LINE_H + 1.5
            else:
                lines = pdf.multi_cell(180.0, LINE_H, body, align="L", dry_run=True, output="LINES")
                h += max(1, len(lines)) * LINE_H + 1.5
        return h

    for idx_s, sec in enumerate(sections):
        sec_h = _estimate_section_height(sec)
        is_last_sec = idx_s == len(sections) - 1
        needed_h = sec_h + (sal_box_h if is_last_sec else 0.0)

        # 智慧防孤兒分頁：若本子章節（含最後一段的年薪框）放不下，且目前不在頁首，則整個子章節移至次頁
        if pdf.get_y() > 40.0 and (pdf.get_y() + needed_h > PAGE_BOTTOM_LIMIT):
            pdf.add_page()

        if sec["heading"]:
            y_h = pdf.get_y()
            pdf.set_fill_color(241, 245, 249)
            pdf.rect(14, y_h, 182, 5.8, style="F")
            pdf.set_fill_color(*acc_d)
            pdf.rect(14, y_h, 1.6, 5.8, style="F")
            pdf.set_xy(17.8, y_h + 0.8)
            pdf.set_font("CJK", "B", 8.8)
            pdf.set_text_color(*slate_900)
            pdf.cell(174, 4.2, sec["heading"], align="L")
            pdf.ln(7.0)

        for kind, lead, body in sec["items"]:
            if pdf.get_y() > 270.0:
                pdf.add_page()

            if kind in ("bullet_lead", "bullet"):
                y_item = pdf.get_y()
                # 繪製對齊的圓點符號（懸掛縮排）
                pdf.set_xy(BULLET_X, y_item)
                pdf.set_font("CJK", "B", 8.4)
                pdf.set_text_color(*acc_d)
                pdf.cell(3.4, LINE_H, "•", align="L")

                pdf.set_xy(TEXT_X, y_item)
                pdf.set_font("CJK", "", 8.3)
                pdf.set_text_color(*slate_700)
                if kind == "bullet_lead":
                    pdf.multi_cell(
                        TEXT_W,
                        LINE_H,
                        f"**{lead}**：{body}",
                        align="L",
                        markdown=True,
                    )
                else:
                    pdf.multi_cell(TEXT_W, LINE_H, body, align="L")
                pdf.ln(1.3)
            else:
                pdf.set_x(15.5)
                pdf.set_font("CJK", "", 8.3)
                pdf.set_text_color(*slate_700)
                pdf.multi_cell(180.5, LINE_H, body, align="L")
                pdf.ln(1.3)

        pdf.ln(0.8)

    # ==========================================================
    # 三、美國有效年薪子集參考（靠左對齊、具跨頁保護）
    # ==========================================================
    if sal_body:
        pdf.ln(1.2)
        _draw_info_box(
            "三、美國有效年薪子集參考（僅供國際市場對照）",
            sal_body,
            (241, 245, 249),
            (3, 105, 161),
            (2, 132, 199),
        )

    out = pdf.output()
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")
