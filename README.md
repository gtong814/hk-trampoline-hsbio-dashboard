# HK 彈床衝浪 × HSBIO 整合監控儀表板

整合 **「HK 彈床 × 衝浪帶 × 共振爆升」** 與 **「HSBIO 恒生生物科技指數成分股」** 的單頁分頁式靜態監控看板，採用 **綠升紅跌** 配色，並透過 GitHub Actions 定期更新數據與部署至 GitHub Pages。

線上網址（部署完成後）：
`https://gtong814.github.io/hk-trampoline-hsbio-dashboard/`

---

## 專案結構

```text
hk-trampoline-hsbio-dashboard/
├── index.html                        # 整合版前端（分頁切換 + 共用排序/格式化工具 DashCore）
├── requirements.txt                  # Python 依賴套件
├── .github/
│   └── workflows/
│       └── update_dashboards.yml     # 定期更新 JSON 與部署 GitHub Pages 的工作流程
├── scripts/
│   ├── update_latest.py              # 產出 HK 彈床衝浪資料（可依實際檔名調整）
│   └── update_hsbio.py               # 產出 HSBIO 成分股監控資料
└── data/
    ├── latest.json                   # HK 彈床衝浪前端資料
    └── hsbio_dashboard.json          # HSBIO 成分股前端資料
