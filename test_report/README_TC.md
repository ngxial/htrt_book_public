# 測試報告 —— 附錄 D 的原始素材

[English](README.md)

書裡附錄 D 說「完整素材隨書公開」，指的就是這個目錄。裡面是那些案例背後的
日誌、算圖，以及三項發現的完整推導。

**這裡不重述結論。** 結論在書上：附錄 D §D.1 是 T 系列、§D.2 是 P 系列、
§D.3 是測試本身翻出來的三件事。判定去書上看，證據來這裡找。

先看 [`INDEX.md`](INDEX.md) —— 它把每一個案例代號對到它的檔案。

---

## 目錄結構

```
test_report/
├── INDEX.md          代號 → 檔案
├── environment.md    哪台機器扮演什麼角色、場景組態、種子
├── T-series/         T0w T1w T2w T3w T5w T6w T7w
├── P-series/         p0 … p7
├── findings/         §D.3 三項發現的推導
└── tools/            D7_apply.py、D8_apply.py
```

有兩件事看起來像出錯，其實不是：

- **沒有 T4w。** 書上的 T 系列是七個案例，編號中間有個洞。T4w 不存在，
  不是檔案遺失。
- **T5w 沒有 Worker 端的日誌。** 那個案例要證明的是 **Server 端報表**的性質，
  所以證據在 Server 的日誌裡。
  詳見 [`T-series/T5w/README.md`](T-series/T5w/README.md)。

---

## 這些日誌是什麼

| 檔名樣式 | 來自哪一端 | 記錄什麼 |
|---|---|---|
| `*-case_log.txt`、`*_win_log.txt` | Windows Worker | Worker 看到什麼、印出什麼 |
| `*_m.log` | Mac mini Server | 派工、重新連線、各 Worker 的統計報表 |
| `*_jetson.log` | Jetson Worker | 只有 P7 有 —— 第三個平台 |

T 系列每個案例都有 Worker 端與 Server 端兩份。T3w 多一份 `d7_t3_log.txt`：
那是 **D7 修正之後**同一個失敗的紀錄，有了它
`findings/T3w_misleading_message.md` 才做得出修正前後的對照。

P 系列每一輪的目錄裡都有算圖、對應的 `_denoised` 版本，以及那一輪的 Server 日誌。

---

## 怎麼重現一個案例

`environment.md` 裡有機器角色、場景組態與種子。兩件特別容易弄錯的事：

1. **場景檔是走 HTTP、由 8090 埠提供的。** T 系列有好幾個案例是**刻意把這條路
   弄壞**——指向不存在的位址、擋掉那個埠、把檔案截斷。重現它們要連那個破壞
   一起重現，不是把算圖器跑起來就好。
2. **`horse.obj` 不在這個 repo 裡。** Mode 4 需要它。取得方式與不隨書散布的
   理由，見 repo 根目錄的 `THIRD_PARTY_NOTICES.md`。

## `.pfm` 中介檔要怎麼重新產生

沒有收進來：未壓縮的 32-bit 浮點，單檔約 5～9 MB，而且算圖器可以重新算出來。
`environment.md` 說明怎麼產生，以及**為什麼 PNG 不能拿來替代**——
線性值 8.0 會被截頂到 PNG 的上限，而這正是 P6 那項發現的核心。

---

## 讀這些數字之前

`findings/` 三項裡有兩項講的是**量測**本身，不是算圖器：一份完全正確卻會誤導的
報表，以及一個完全正確卻把結論整個翻過來的統計量。

如果你要核對這些日誌裡的算術，**先讀**
[`findings/T5w_four_rows_one_machine.md`](findings/T5w_four_rows_one_machine.md)。
它說明了為什麼「把顯示的總計除以顯示的塊數」驗不了顯示的平均值，
以及為什麼用固定容差去驗，塊數少的那幾列會出現**假的**不符。
