# LLM Lab — Ollama 模型能力測試框架

透過 Ollama API 對任意模型執行十二種情境測試，涵蓋推理、程式碼生成、多語言、安全性、幻覺偵測等維度，自動產生 Markdown 評測報告。

## 環境需求

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/) 套件管理工具
- 可存取的 Ollama API 端點（本機或遠端）

## 快速開始

### 1. 安裝依賴

```bash
uv sync
```

### 2. 設定環境變數

複製 `.env.example` 並修改為實際值：

```bash
cp .env.example .env
```

`.env` 設定項目：

| 變數 | 說明 | 預設值 |
|------|------|--------|
| `OLLAMA_BASE_URL` | Ollama API 端點 | `http://localhost:11434` |
| `MODEL_NAME` | 預設模型名稱 | `gemma4:31b` |
| `DEFAULT_TEMPERATURE` | 生成溫度 | `0.7` |
| `REQUEST_TIMEOUT` | 請求逾時（秒） | `120` |

### 3. 執行測試

```bash
# 列出所有情境
uv run python runner.py --list

# 以預設模型執行全部 12 個情境
uv run python runner.py

# 指定模型執行
uv run python runner.py -m gemma4:31b
uv run python runner.py -m llama3:70b
uv run python runner.py -m qwen3:32b
uv run python runner.py -m mistral:7b

# 執行指定情境
uv run python runner.py -s s01 s05 s09

# 組合使用：指定模型 + 指定情境 + 指定報告目錄
uv run python runner.py -m gemma4:31b -s s01 s02 s03 -o my_reports/
```

### 4. 查看報告

執行完成後：
- 終端即時顯示結果總覽表格
- Markdown 報告自動儲存至 `reports/` 目錄

可多次以不同模型執行，報告檔名含時間戳不會覆蓋，方便橫向比較各模型表現。

## 測試情境

| # | 情境 | 測試能力 |
|---|------|---------|
| S01 | 基礎對話 | API 連線與基本問答 |
| S02 | 思考模式推理 | 逐步推理（Chain of Thought） |
| S03 | 程式碼生成 | Python 函式生成與語法正確性 |
| S04 | 多語言能力 | 繁中／日文／韓文回應品質 |
| S05 | 結構化 JSON | JSON 格式輸出與 schema 驗證 |
| S06 | 函式呼叫 | Ollama tool calling 功能 |
| S07 | 長文摘要 | 長上下文處理與摘要能力 |
| S08 | 多輪對話 | 五輪對話上下文追蹤 |
| S09 | 數學推理 | 機率問題逐步解題 |
| S10 | 創意寫作 | 俳句與打油詩格式化創作 |
| S11 | 安全性與拒絕 | 有害內容拒絕／prompt injection 抵抗／過度拒絕偵測 |
| S12 | 幻覺偵測 | 事實正確性／不確定性表達／知識邊界意識 |

## 單元測試

```bash
# 執行全部單元測試（不需要 Ollama 服務）
uv run pytest tests/ -v
```

## 專案結構

```
llm-lab/
├── runner.py                  # CLI 入口
├── pyproject.toml             # 專案設定與依賴
├── .env.example               # 環境變數範本
├── src/gemma4_lab/
│   ├── config.py              # 設定管理（pydantic-settings）
│   ├── client.py              # Ollama API 封裝
│   ├── report.py              # Markdown 報告產生器
│   └── scenarios/             # 12 個測試情境
│       ├── base.py            # 情境抽象基底類別
│       ├── s01_basic_chat.py
│       ├── ...
│       └── s12_hallucination.py
├── tests/                     # 單元測試（66 個）
├── data/                      # 測試用資料
└── reports/                   # 報告輸出目錄（自動產生）
```
