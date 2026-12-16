import re
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Dict, List, Optional, Tuple

try:
    from google import genai
    from google.genai import types
except Exception:  # pragma: no cover
    genai = None
    types = None


AVAILABLE_MODELS: List[str] = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]

DEFAULT_FALLBACK_ORDER: List[str] = list(AVAILABLE_MODELS)


def _create_genai_client(api_key: str, timeout_sec: float):
    """建立附帶原生 HTTP 逾時設定之 Gemini Client，避免逾時後底層連線殘留。"""
    timeout_ms = max(int(timeout_sec * 1000), 1000)
    if types is not None and hasattr(types, "HttpOptions"):
        try:
            return genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        except Exception:
            pass
    return genai.Client(api_key=api_key)


def resolve_api_key(ui_api_key: str = "") -> Tuple[str, str]:
    """解析 API Key 來源：手動輸入 → 系統環境變數 → Streamlit Secrets（安全防呆）。"""
    cleaned_ui = (ui_api_key or "").strip()
    if cleaned_ui:
        return cleaned_ui, "手動輸入"

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env_key = (os.environ.get(env_name) or "").strip()
        if env_key:
            return env_key, "系統環境變數"

    try:
        import streamlit as st

        for secret_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            secret_val = st.secrets.get(secret_name, "")
            if secret_val and str(secret_val).strip():
                return str(secret_val).strip(), "Streamlit Secrets"
    except Exception:
        pass

    return "", "未設定"


def test_api_key(ui_api_key: str = "", timeout_sec: float = 6.0) -> Tuple[bool, str]:
    """以極輕量請求驗證金鑰有效性（不消耗生成配額，且不受單一模型 503 影響）。"""
    api_key, key_source = resolve_api_key(ui_api_key)
    if genai is None:
        return False, "未安裝 google-genai 套件，無法連線驗證。"
    if not api_key:
        return False, "尚未偵測到金鑰，請先貼上金鑰後點擊「套用並測試金鑰」。"

    def _ping():
        client = _create_genai_client(api_key, timeout_sec)
        next(iter(client.models.list()), None)
        return True

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_ping)
    try:
        future.result(timeout=timeout_sec)
        return True, f"金鑰有效，連線正常（{key_source}）。"
    except FuturesTimeoutError:
        return False, f"連線驗證逾時（>{timeout_sec:.0f} 秒），請檢查網路狀態。"
    except Exception as exc:
        msg = str(exc)
        if "API_KEY_INVALID" in msg.upper() or "400" in msg or "403" in msg:
            return False, "金鑰無效或無權限，請確認是否貼錯或有多餘空白。"
        return False, f"驗證失敗：{msg[:120]}"
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _build_model_queue(primary_model: str) -> List[str]:
    """建立主模型優先、其餘可用模型依序備援的清單（去重保序）。"""
    chosen = (primary_model or "").strip()
    queue: List[str] = []
    if chosen:
        queue.append(chosen)
    for m in DEFAULT_FALLBACK_ORDER:
        if m not in queue:
            queue.append(m)
    return queue


def _clean_feat_label(raw_name: str) -> str:
    s = str(raw_name or "").strip()
    for prefix in ("cert_std:", "skill:", "cert_", "std_"):
        if s.startswith(prefix):
            return s[len(prefix):]
    return s


def analyze_top_feature_alignment(
    selected_certs_stds: List[str],
    selected_skills: List[str],
    top_family_name: str,
    top_features_by_family: Dict[str, List[Dict]],
    top_n: int = 10,
) -> Tuple[List[str], List[str]]:
    """比對使用者已勾選條件與首選家族 Top-N 高權重特徵，回傳 (已命中清單, 未命中缺口清單)。"""
    selected_norm = {
        _clean_feat_label(x).lower()
        for x in (selected_certs_stds + selected_skills)
        if str(x or "").strip()
    }
    feat_items = top_features_by_family.get(top_family_name, [])
    matched_top: List[str] = []
    missing_top: List[str] = []
    seen_norm = set()

    for item in feat_items[:top_n]:
        if isinstance(item, dict) and item.get("feature"):
            clean_f = _clean_feat_label(str(item["feature"]))
            key_norm = clean_f.lower()
            if not key_norm or key_norm in seen_norm:
                continue
            seen_norm.add(key_norm)
            if key_norm in selected_norm:
                matched_top.append(clean_f)
            else:
                missing_top.append(clean_f)

    return matched_top, missing_top


def _format_prompt(
    selected_certs_stds: List[str],
    selected_skills: List[str],
    rankings: List[Dict],
    top_features_by_family: Dict[str, List[Dict]],
    salary_summary: Optional[Dict] = None,
) -> str:
    top_1 = rankings[0] if rankings else {}
    top_2 = rankings[1] if len(rankings) > 1 else {}
    top_3 = rankings[2] if len(rankings) > 2 else {}

    top_1_name = top_1.get("job_family", "未提供")
    top_1_prob = top_1.get("probability", 0.0)
    top_2_name = top_2.get("job_family", "未提供")
    top_2_prob = top_2.get("probability", 0.0)
    top_3_name = top_3.get("job_family", "未提供")
    top_3_prob = top_3.get("probability", 0.0)

    clean_certs = [_clean_feat_label(c) for c in selected_certs_stds]
    certs_text = "、".join(clean_certs) if clean_certs else "無"
    skills_text = "、".join(selected_skills) if selected_skills else "無"

    matched_top, missing_top = analyze_top_feature_alignment(
        selected_certs_stds=selected_certs_stds,
        selected_skills=selected_skills,
        top_family_name=top_1_name,
        top_features_by_family=top_features_by_family,
        top_n=10,
    )

    matched_text = "、".join(matched_top) if matched_top else "尚未命中首選家族 Top-10 高權重特徵"
    missing_text = "、".join(missing_top[:6]) if missing_top else "已涵蓋主要高權重特徵，建議依目標 JD 深化"

    salary_text = "未提供"
    if isinstance(salary_summary, dict) and salary_summary:
        med = salary_summary.get("median_usd")
        n_cnt = salary_summary.get("sample_count")
        if med is not None and n_cnt is not None:
            salary_text = f"美國有效樣本 {n_cnt:,} 筆，年薪中位數約 ${med:,.0f} USD"

    market_guidance = (
        f"結合美國市場年薪參考數據（{salary_text}；請於內文明確註記此數據僅供美國市場參考、不直接等同台灣薪資），客觀評估目前條件的市場競爭位階。"
        if salary_text != "未提供"
        else f"結合「{top_1_name}」在 IT 職場的招募門檻與資歷分級，客觀評估目前條件偏向概念入門期、轉職過渡期或成熟實戰期。"
    )

    return f"""
你是一位兼具技術深度與招募視角的資深 IT 職涯與架構分析顧問。請依據以下機器學習模型預測結果與求職者背景條件，產出結構清晰、具體可落地的繁體中文職涯診斷報告（總字數控制在 450～600 字之間，每個要點務必獨立換行且精煉具體，嚴禁在內文中標註字數統計（如「(92字)」）或任何提示詞說明，避免空泛套話）：

- 首選適配職務家族：{top_1_name}（預測機率 {top_1_prob * 100:.1f}%）
- 次要候選職務家族：{top_2_name}（預測機率 {top_2_prob * 100:.1f}%）
- 第三候選職務家族：{top_3_name}（預測機率 {top_3_prob * 100:.1f}%）
- 已具備客觀認證（證照／管理框架）：{certs_text}
- 已具備實務技能：{skills_text}
- 已命中首選家族高權重特徵：{matched_text}
- 尚未具備的首選家族高權重缺口特徵：{missing_text}
- 市場薪資參考摘要：{salary_text}

請嚴格使用以下兩個 Markdown 三級標題（標題獨立成行，下方以「- **小標**：內容」條列輸出，不要新增其他三級標題）：
### 適配度解析
- **首選家族競爭力定位**：結合預測機率（{top_1_prob * 100:.1f}%）與已具備條件，剖析為何模型將其判定為首要落點，並指出目前履歷結構的優勢與潛在短板。
- **跨界職能與多軌潛力**：對照次選（{top_2_name}，{top_2_prob * 100:.1f}%）與第三候選方向，說明技能組合在實務職場中的跨界重疊度與轉型彈性。
- **競爭位階與階段評估**：{market_guidance}

### 補強與行動建議
- **關鍵技能與認證補強順序**：針對上述「高權重缺口特徵」，排出 1～2 個最優先補齊的核心技術堆疊或認證方向，並說明原因。
- **可寫進履歷的作品集實作題目**：設計一個具體、可驗證的微型實作專案（明確列出建議使用的工具組合與產出指標），幫助求職者將理論或證照轉化為實戰證明。
- **履歷與面試敘事包裝策略**：提供具體的自我介紹或履歷撰寫切入點，教求職者如何在面試中放大既有優勢、化解目前缺乏的實務經驗疑慮。
- **目標職缺說明書（JD）精準對照**：提醒不同企業對職稱的實際技術要求差異極大，投遞前務必逐條比對目標 JD 的必備條件進行客製化微調。
""".strip()



def _mask_secret(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "***API_KEY***")
    return text


def _classify_error_tag(err_text: str) -> str:
    up = err_text.upper()
    if "逾時" in err_text or "TIMEOUT" in up:
        return "逾時"
    if "503" in up or "UNAVAILABLE" in up:
        return "503高負載"
    if "429" in up or "RESOURCE_EXHAUSTED" in up:
        return "429配額上限"
    if "404" in up or "NOT_FOUND" in up:
        return "404模型停用"
    if "API_KEY_INVALID" in up or "API KEY NOT VALID" in up:
        return "金鑰無效"
    if "400" in up or "INVALID_ARGUMENT" in up:
        return "參數不相容"
    if "403" in up or "PERMISSION_DENIED" in up:
        return "權限未開放"
    if "空白" in err_text:
        return "回傳空白"
    return "異常"


def _generate_offline_fallback(
    selected_certs_stds: List[str],
    selected_skills: List[str],
    rankings: List[Dict],
    top_features_by_family: Dict[str, List[Dict]],
    errors_log: List[str],
    attempt_tags: Optional[List[str]] = None,
    api_key_to_mask: str = "",
) -> Dict[str, str]:
    top_1 = rankings[0] if rankings else {}
    top_2 = rankings[1] if len(rankings) > 1 else {}

    top_1_name = top_1.get("job_family", "尚未產出預測")
    top_1_prob = top_1.get("probability", 0.0)
    top_2_name = top_2.get("job_family", "無")
    top_2_prob = top_2.get("probability", 0.0)


    clean_certs = [_clean_feat_label(c) for c in selected_certs_stds]
    certs_text = "、".join(clean_certs) if clean_certs else "無"
    skills_text = "、".join(selected_skills) if selected_skills else "無"

    matched_top, missing_top = analyze_top_feature_alignment(
        selected_certs_stds=selected_certs_stds,
        selected_skills=selected_skills,
        top_family_name=top_1_name,
        top_features_by_family=top_features_by_family,
        top_n=10,
    )
    matched_text = (
        "、".join(matched_top)
        if matched_top
        else "尚未命中首選家族 Top-10 高權重特徵（建議優先強化核心代表技能）"
    )
    missing_text = (
        "、".join(missing_top[:5])
        if missing_top
        else "已完整涵蓋首選家族主要高權重特徵，建議依目標 JD 深化實戰深度"
    )
    strength_hint = (
        f"已命中的高權重優勢（{'、'.join(matched_top[:3])}）"
        if matched_top
        else "既有證照／合規框架與實務專案成果"
    )

    analysis_md = f"""
### 適配度解析（離線結構化模板模式）

- **最高適配職務家族**：`{top_1_name}`（模型預測機率 `{top_1_prob * 100:.1f}%`）
- **次要候選方向**：`{top_2_name}`（`{top_2_prob * 100:.1f}%`），建議可一併對照角色重疊度。
- **已勾選客觀認證（證照／框架）**：`{certs_text}`
- **已勾選能力條件（技能）**：`{skills_text}`
- **已命中首選家族高權重特徵**：`{matched_text}`
""".strip()

    advice_md = f"""
### 補強與行動建議

- **最優先補強缺口（首選家族高權重未命中特徵）**：`{missing_text}`（依線性模型區辨權重排序）。
- **個人化行動策略**：先將{strength_hint}轉化為可量化的履歷與作品集亮點，再針對上述缺口與目標職缺說明書（Job Description）規劃階段性補強。
""".strip()

    full_md = f"{analysis_md}\n\n{advice_md}"
    masked_logs = [_mask_secret(e, api_key_to_mask) for e in errors_log]

    if attempt_tags:
        reason_summary = "嘗試順序：" + " → ".join(attempt_tags)
    elif masked_logs:
        reason_summary = "；".join(masked_logs)
    else:
        reason_summary = "未取得雲端 API 回應"

    return {
        "mode_label": "離線結構化模板模式",
        "content": full_md,
        "mode": "離線結構化模板模式",
        "model_used": "離線模板",
        "key_source": "未啟用雲端呼叫",
        "fallback_reason": reason_summary,
        "fallback_details": "\n".join(f"- {line}" for line in masked_logs),
        "markdown": full_md,
    }


def _extract_response_text(response) -> str:
    """從 candidates.content.parts 拼接非思考（non-thought）正文，避免殘缺片段。"""
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        chunks: List[str] = []
        for part in parts:
            if getattr(part, "thought", False):
                continue
            p_text = getattr(part, "text", None)
            if p_text:
                chunks.append(str(p_text))
        joined = "".join(chunks).strip()
        if joined:
            return joined
    return (getattr(response, "text", None) or "").strip()


def _clean_cloud_markdown(raw_text: str) -> str:
    """清理模型輸出偶發之字數標註、反引號誤包標題與殘留符號。"""
    text = (raw_text or "").strip()
    text = re.sub(r"\s*[\(（]\s*\d+\s*字\s*[\)）]\s*", " ", text)
    text = re.sub(r"(?m)^\s*[\(（]?\d+\s*字\s*[\)）]\s*$", "", text)
    text = re.sub(r"`\s*(#{2,3}\s*[^`\n]+?)\s*`", r"\1", text)
    text = re.sub(r"^\*{1,2}\s*[：:]\s*", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _validate_cloud_response(response, text: str) -> Tuple[bool, str]:
    """檢核雲端回應是否完整，避免 MAX_TOKENS 截斷或斷頭斷尾殘文直接顯示。"""
    if not text:
        return False, "回傳空白"

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish_reason = str(getattr(candidates[0], "finish_reason", "") or "").upper()
        if "MAX_TOKENS" in finish_reason:
            return False, "輸出截斷(MAX_TOKENS)"

    if "適配度解析" not in text or "補強與行動建議" not in text:
        return False, "缺少必要章節"

    head_part, tail_part = text.split("補強與行動建議", 1)
    if len(text) < 240 or len(head_part.strip()) < 90 or len(tail_part.strip()) < 90:
        return False, "輸出過短疑遭截斷"

    if re.search(r"[\(（]\d{1,4}\s*$", text):
        return False, "尾端殘留截斷片段"

    if not re.search(r"[。！？\.\)\）\*`]$", text):
        return False, "尾端未正常結束"

    return True, ""


def _call_model_with_timeout(client, candidate_model: str, prompt: str, timeout_sec: float):
    """使用非阻塞執行緒池執行單次模型請求；放寬輸出上限並對 Flash 模型關閉思考預算以防截斷。"""
    def _build_config(disable_thinking: bool):
        if types is None:
            return None
        kwargs = {"max_output_tokens": 4096, "temperature": 0.4}
        if disable_thinking and hasattr(types, "ThinkingConfig"):
            try:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            except Exception:
                pass
        return types.GenerateContentConfig(**kwargs)

    def _invoke():
        use_no_think = "flash" in candidate_model.lower()
        gen_config = _build_config(disable_thinking=use_no_think)
        try:
            if gen_config is not None:
                return client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=gen_config,
                )
            return client.models.generate_content(
                model=candidate_model,
                contents=prompt,
            )
        except Exception as exc:
            if use_no_think and "thinking" in str(exc).lower():
                fallback_cfg = _build_config(disable_thinking=False)
                return client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=fallback_cfg,
                )
            raise

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_invoke)
    try:
        return future.result(timeout=timeout_sec)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

def generate_career_advice(
    selected_certs_stds: List[str],
    selected_skills: List[str],
    rankings: List[Dict],
    top_features_by_family: Dict[str, List[Dict]],
    salary_summary: Optional[Dict] = None,
    ui_api_key: str = "",
    model_name: str = AVAILABLE_MODELS[0],
    force_offline: bool = False,
    total_timeout_sec: float = 45.0,
    per_call_timeout_sec: float = 20.0,
) -> Dict[str, str]:
    """
    產出職涯適配度解析與行動建議。
    遇錯或逾時直接切換下一個備援模型（單次 20 秒 / 整體 45 秒）；
    若所有雲端模型皆失敗、逾時或無金鑰，自動退回離線結構化模板模式。
    """
    errors_log: List[str] = []

    if force_offline:
        errors_log.append("使用者手動選擇強制離線模式")
        return _generate_offline_fallback(
            selected_certs_stds=selected_certs_stds,
            selected_skills=selected_skills,
            rankings=rankings,
            top_features_by_family=top_features_by_family,
            errors_log=errors_log,
        )

    api_key, key_source = resolve_api_key(ui_api_key)

    if genai is None or not api_key:
        if genai is None:
            errors_log.append("未安裝 google-genai 套件")
        if not api_key:
            errors_log.append("未偵測到可用的 GEMINI_API_KEY")
        return _generate_offline_fallback(
            selected_certs_stds=selected_certs_stds,
            selected_skills=selected_skills,
            rankings=rankings,
            top_features_by_family=top_features_by_family,
            errors_log=errors_log,
        )

    prompt = _format_prompt(
        selected_certs_stds=selected_certs_stds,
        selected_skills=selected_skills,
        rankings=rankings,
        top_features_by_family=top_features_by_family,
        salary_summary=salary_summary,
    )

    model_queue = _build_model_queue(model_name)

    try:
        client = _create_genai_client(api_key, per_call_timeout_sec)
    except Exception as exc:
        errors_log.append(f"初始化 Gemini Client 失敗：{exc}")
        return _generate_offline_fallback(
            selected_certs_stds=selected_certs_stds,
            selected_skills=selected_skills,
            rankings=rankings,
            top_features_by_family=top_features_by_family,
            errors_log=errors_log,
        )

    deadline = time.monotonic() + total_timeout_sec
    attempt_tags: List[str] = []

    for idx, candidate_model in enumerate(model_queue):
        if idx > 0:
            time.sleep(0.8)
        remaining = deadline - time.monotonic()
        if remaining <= 1.5:
            errors_log.append(f"已達整體雲端等待上限（{total_timeout_sec:.0f} 秒），自動切回離線模板")
            attempt_tags.append(f"達總上限({total_timeout_sec:.0f}s)")
            break

        call_timeout = min(per_call_timeout_sec, remaining)
        try:
            response = _call_model_with_timeout(
                client=client,
                candidate_model=candidate_model,
                prompt=prompt,
                timeout_sec=call_timeout,
            )
            raw_text = _extract_response_text(response)
            text = _clean_cloud_markdown(raw_text)
            is_valid, invalid_reason = _validate_cloud_response(response, text)
            if is_valid:
                fallback_note = ""
                if candidate_model != model_name or len(errors_log) > 0:
                    fallback_note = (
                        f"\n\n> *備援路由說明：原請求模型 `{model_name}` 遇到暫時性限制或不可用，已自動切換至 `{candidate_model}` 完成生成。*"
                    )
                final_md = f"{text}{fallback_note}"
                return {
                    "mode_label": f"引用 Gemini API 雲端模式（{candidate_model}）",
                    "content": final_md,
                    "mode": "引用 Gemini API 雲端模式",
                    "model_used": candidate_model,
                    "key_source": key_source,
                    "fallback_reason": " → ".join(attempt_tags) if attempt_tags else "",
                    "fallback_details": "\n".join(f"- {_mask_secret(e, api_key)}" for e in errors_log),
                    "markdown": final_md,
                }
            errors_log.append(f"{candidate_model} {invalid_reason}")
            attempt_tags.append(f"{candidate_model}({invalid_reason})")
        except FuturesTimeoutError:
            errors_log.append(f"{candidate_model} 逾時（>{call_timeout:.1f} 秒）")
            attempt_tags.append(f"{candidate_model}(逾時)")
        except Exception as exc:
            err_str = str(exc)
            errors_log.append(f"{candidate_model}：{err_str}")
            attempt_tags.append(f"{candidate_model}({_classify_error_tag(err_str)})")

    return _generate_offline_fallback(
        selected_certs_stds=selected_certs_stds,
        selected_skills=selected_skills,
        rankings=rankings,
        top_features_by_family=top_features_by_family,
        errors_log=errors_log,
        attempt_tags=attempt_tags,
        api_key_to_mask=api_key,
    )
