# IT 職務家族適配度預測與 AI 職涯建議系統（KDD × MLOps）

🔗 **線上互動展示系統（免登入、免金鑰即可體驗）：** https://it-job-fit-mlops-linkedin.streamlit.app  
📦 **GitHub 專案倉庫：** https://github.com/huangcc1983/It-job-fit-mlops_Linkedin  
📄 **模型規格書：** [`MODEL_CARD.md`](./MODEL_CARD.md) ｜ 🧪 **單元測試與 CI：** [`tests/test_predictor.py`](./tests/test_predictor.py) · [`.github/workflows/ci.yml`](./.github/workflows/ci.yml)

<p align="left">
  <a href="https://it-job-fit-mlops-linkedin.streamlit.app">
    <img src="assets/qr_streamlit_app.png" alt="Streamlit App QR Code" width="180" />
  </a>
</p>

本專案結合 **KDD（資料庫知識發現）** 與 **MLOps（機器學習營運）** 雙軌架構，從 134.8 萬筆 LinkedIn 公開招募資料收斂出 72,700 筆 IT 建模母體，訓練輕量化多類別分類器（`LinearSVC + CalibratedClassifierCV`），並整合 **Google Gemini API 雙模式容錯引擎**與 **Streamlit 互動式儀表板**，提供 6 大 IT 職務家族適配度預測、特徵權重可解釋性解析與美國有效年薪子集洞察。

## 核心架構與技術亮點

- **嚴謹防洩漏資料工程（Step 1–4）：** 透過五階段漏斗淨化收斂至 6 大 IT 職務家族（72,700 筆），於特徵篩選前即採 80/20 分層切分隔離封存測試集（訓練集 58,160 筆／封存測試集 14,540 筆）。
- **高維稀疏特徵與機率校準模型（Step 5–8）：** 整合 44 項客觀證照／管理框架與 1,551 項 TF-IDF 實務技能（`min_df=100`，共 1,595 維 G3-A 特徵），於封存測試集取得 **Macro F1 = 0.7741、Accuracy = 0.7801**。
- **MLOps 輕量化封裝與雲端部署（Step 9–10）：** 徹底解耦超過 6 GB 原始大檔，將美國有效年薪子集（n = 7,635）由 94.70 MB 無損壓縮至 **1.96 MB**（`step8_us_salary_subset.csv.gz`），全專案僅 **2.56 MiB** 即可於免費雲端容器快速冷啟動。
- **雙模式容錯與同條件快取架構：** 支援無金鑰或強制離線時自動退避至「離線結構化模板」，並於側邊欄設定 Gemini API Key 後啟用雲端職涯建議，內建單次 20 秒／總預算 45 秒逾時控管、5 模型自動備援路由與同條件 `session_state` 快取。

## 研究邊界與後續方向

- 年薪統計與 RidgeCV 模型限於美國有效年薪子集（n = 7,635，MAE 約 `$24,000 USD`），僅供國際市場統計相關性參考（非因果推論），不直接等同全體建模母體或台灣薪資水準。
- 弱監督標籤規則雜訊收緊、履歷雙向比對與 `app.py` 模組化重構列為 V2 演進項目。

## 本機啟動與測試

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py