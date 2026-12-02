# 人工評分（只有 ID 和分數）

訊息原文不上傳 GitHub，所以這裡只放 ID 和分數；要看訊息，用 ID 對回本機的評分表。

| 檔案 | 內容 |
| --- | --- |
| `exp3_江柏賢.csv`、`exp3_吳則顯.csv` | 實驗三 30 筆查證結果的第一輪獨立評分（row_id 對應 `data/exp3/rating_sheet.csv`） |
| `exp3_吳則顯_revised.csv`、`exp3_江柏賢_revised.csv` | 實驗三討論高分歧 3 題（4 列：`row 15/30`、`row 18`、`row 20`）後的修訂評分 |
| `exp3_rating_key.csv` | 實驗三每個 row_id 是哪種查證模式（評分時隱藏） |
| `exp2_吳則顯_round1.csv` | 實驗二 50 則，吳則顯獨立評分第一輪 |
| `exp2_江柏賢_round1.csv` | 實驗二 50 則，江柏賢獨立評的第一輪 |
| `exp2_江柏賢_round2.csv` | 實驗二第二輪：第一輪與 AI 評分者不同的 18 則，看過 AI 理由後自行維持或修改（改了 15 則） |
| `exp2_吳則顯_revised.csv`、`exp2_江柏賢_revised.csv` | 實驗二對齊三項判準並討論分歧後的修訂評分（保留編號 37 一則分歧） |
| `exp2_ai_claude.csv` | 實驗二 AI 評分者（Claude），只當額外對照，不算人工評分 |

實驗二的「編號」對應 `prepare_scam_span_review.py` 產生的評分表。沒有顯示片段的案例（編號 2、4、11、22），「已標片段都合理」留空。
