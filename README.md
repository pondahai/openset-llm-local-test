# openset-llm 本機純 CPU（Windows WSL2）佈署與實測紀錄

在一般無獨顯筆電（Intel Core i5-1135G7 / AVX-512）上透過 **Windows WSL2** 佈署 [opensetlabs/openset-llm](https://github.com/opensetlabs/openset-llm)，實測純 CPU 運行 27B 三元量化模型 **`Ternary-Bonsai-2-27B`**（含 MTP 推測解碼與 64K 長上下文）的完整流程與效能數據。

![openset-llm Web UI 問答實測截圖 (800x600)](./assets/webui-demo.png)

---

## 緣起

在 GitHub 上看到 [opensetlabs/openset-llm](https://github.com/opensetlabs/openset-llm) 這個專案，主打**不需要獨立顯示卡、僅用純 CPU 與約 8 GB RAM** 就能在本地端運行 27B 參數等級的大型語言模型：

- 底層模型採用 PrismML 的 **`Ternary-Bonsai-2-27B`**（基於 `Qwen3.8-27B` 混合注意力架構，75% 線性注意力 + 25% 全注意力），將權重壓縮為三元值 `{-1, 0, +1}`（`PTQ1_0` 緊密打包約 5.95 GB）。
- 結合嫁接自 `Qwen3.8-27B` 的 **Multi-Token Prediction (MTP)** 頭進行推測解碼（Speculative Decoding），並透過客製化的 **AVX-512 VNNI / VBMI** 指令集核心加速。

因為手邊原本在 NVIDIA DGX Spark 上跑過初代 `Ternary-Bonsai-27B-Q2_0`，因此決定先在日常使用的 Windows 筆電（第 11 代 Tiger Lake i5，無獨顯但具備完整 AVX-512 VNNI + VBMI）上實際驗證 `openset-llm` 的佈署難易度、指令集加速效果、64K 長上下文記憶體開銷與真實推論速度。

---

## 測試環境

| 項目 | 規格 |
| :--- | :--- |
| **作業系統** | Windows + WSL2（Ubuntu） |
| **CPU** | 11th Gen Intel Core i5-1135G7 @ 2.40GHz（4 實體核心 / 8 執行緒） |
| **AVX-512 指令集** | `avx512f`, `avx512bw`, `avx512vl`, **`avx512_vnni`**, **`avx512vbmi`**, `avx512_vbmi2` |
| **系統記憶體** | 實體 64 GB（WSL2 預設分配 31 GiB） |
| **模型檔案** | `Ternary-Bonsai-2-27B-PTQ1_0.gguf`（5.53 GiB）+ `mtp-Qwen3.8-27B-Q4_0.gguf`（1.2 GiB）嫁接為 `model.gguf`（5.8 GB，65 blocks） |
| **實際載入後端** | `libggml-cpu-icelake.so`（AVX-512 VNNI + VBMI 完整快速路徑） |

---

## 佈署方法（Windows WSL2）

### 1. 安裝 WSL2 Ubuntu

在 Windows PowerShell 中確認已啟用 WSL2 後，安裝 Ubuntu 發行版：

```powershell
wsl --status
wsl --install -d Ubuntu --no-launch
```

### 2. Clone 專案並檢測 CPU 路徑

進入 WSL2 並執行環境檢測：

```bash
git clone https://github.com/opensetlabs/openset-llm /root/openset-llm
cd /root/openset-llm
./install.sh --check
```

若 CPU 支援 AVX-512 VNNI + VBMI，會顯示：

```text
==> CPU: 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz
==> Path: AVX-512 VNNI + VBMI: full fast path
==> RAM: 31963 MiB
```

### 3. 安裝預編譯引擎與 Python 依賴

直接拉取官方預編譯二進位檔（免去本機安裝 CMake / g++ 編譯的時間），並先補齊嫁接腳本所需的 `numpy` 與 `pyyaml`：

```bash
apt-get update && apt-get install -y python3-numpy python3-yaml aria2
cd /root/openset-llm
./install.sh --prebuilt
```

> **下載加速技巧**：實測官方腳本預設單連線 `curl` 直連 Hugging Face CDN 速度偏慢（約 1.3 MB/s），且 16 連線直連容易觸發 CDN 限速。若下載過慢，可改用 `aria2c`（8 連線）搭配鏡像站先下載至 `/root/.openset-llm/models/`，再執行 `--model-only` 完成 MTP 嫁接：
>
> ```bash
> mkdir -p /root/.openset-llm/models
> aria2c -x 8 -s 8 -k 1M --file-allocation=none \
>   -d /root/.openset-llm/models -o base.gguf \
>   'https://hf-mirror.com/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PTQ1_0.gguf'
>
> aria2c -x 8 -s 8 -k 1M --file-allocation=none \
>   -d /root/.openset-llm/models -o mtp-sidecar.gguf \
>   'https://hf-mirror.com/unsloth/Qwen3.8-27B-GGUF/resolve/main/MTP/mtp-Qwen3.8-27B-Q4_0.gguf'
>
> cd /root/openset-llm
> HF_ENDPOINT=https://hf-mirror.com ./install.sh --model-only
> ```
> 實測此方式可穩定在 **11–12 MiB/s**，約 10 分鐘內完成全部下載與嫁接。

### 4. 啟動伺服器（關鍵調校）

在 4 核 8 執行緒的 CPU 上，**務必手動指定 `--threads 4`（對應實體核心數）**，否則預設 `$(nproc)` 開到 8 執行緒會因超執行緒互搶造成嚴重掉速：

```bash
# 基本啟動（4K context，約佔 7.9 GB RAM）
cd /root/openset-llm
./serve --host 0.0.0.0 --port 8080 --threads 4

# 64K 長上下文啟動（記憶體 >= 16 GB 推薦，約佔 11.5 GB RAM）
./serve --host 0.0.0.0 --port 8080 --threads 4 --ctx 65536
```

啟動後即可在 Windows 端直接使用：
- **Web 聊天介面**：`http://127.0.0.1:8080`
- **OpenAI 相容 API**：`http://127.0.0.1:8080/v1`

### 5. 確認 AVX-512 指令集確實啟用

透過檢視運行中 `llama-server` 的記憶體映射，確認載入的是 `icelake`（AVX-512 VNNI + VBMI）而非降級版的 `haswell` / `alderlake`：

```bash
grep libggml-cpu /proc/$(pidof llama-server)/maps | awk '{print $NF}' | sort -u
# 輸出應包含：/root/.openset-llm/bin/libggml-cpu-icelake.so
```

---

## 測試數據

### 1. 執行緒數調校對比（`ctx = 4096`）

| 啟動參數 | 狀態 | Prompt 處理（Prefill） | 生成速度（Decode） | MTP 接受率 | 備註 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `--threads 8`（預設） | 冷啟動首輪 | 6.40 tok/s | 1.18 tok/s | 17.3%（26/150） | 4C8T 超執行緒互搶 |
| `--threads 8`（預設） | 熱快取次輪 | 6.62 tok/s | **0.66 tok/s** | 20.4%（11/54） | 嚴重搶資源與降頻 |
| **`--threads 4`（實體核心）** | **熱快取** | **7.97 tok/s** | **3.09 tok/s** | **30.8%（12/39）** | **速度提升約 4.7 倍** |

### 2. 長上下文與實際使用測試（`--ctx 65536 --threads 4`）

| 測試場景 | Prompt Tokens | 生成 Tokens | Prefill 速度 | Decode 速度 | MTP 接受率 | 備註 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **8K+ 長 Prompt 壓力測試** | 8,591 | 157 | **8.25 tok/s**（1,040.9 s） | **2.80 tok/s**（55.7 s） | **41.4%（87/210，均長 2.24）** | 全程穩定無 OOM |
| **Web UI 繁中問答（上方截圖）** | ~50 | 155 | — | **2.80 tok/s**（55 s） | 開啟 | 回覆流暢、格式完整 |
| **Agent-Loop Resume 命中測試** | 335（命中 322） | 9 | 5.52 tok/s（僅算剩餘 13 tok） | 1.94 tok/s | 22.2%（4/18） | 載入磁碟前綴狀態僅耗時 **0.21 s** |

### 3. 記憶體佔用實測（RSS）

| 上下文長度（`--ctx`） | `llama-server` RSS 佔用 | 備註 |
| :---: | :---: | :--- |
| `4096`（4K） | **~7.9 GB** | 連續待機運行 9.5 小時穩定、Swap 0 |
| `65536`（64K） | **~11.5 GB** | 增加 60K ctx 僅多佔約 3.6 GB（受惠於 75% 線性注意力混合架構） |

---

## 實測心得

1. **實體核心數是關鍵**：在筆電 4C8T CPU 上，直接沿用預設 `$(nproc)` 會讓 AVX-512 執行緒嚴重互搶掉到 `0.66 tok/s`，改成 `--threads 4` 後立刻回到 **`2.8–3.1 tok/s`**。
2. **純 CPU 速度的物理邊界**：官方數據的 `17–20 tok/s` 是在 8 vCPU 伺服器級 Xeon（多通道高頻寬記憶體與高 TDP）測得；在 15–28W 低電壓筆電 4 核雙通道記憶體上，純 CPU 跑 27B 模型能穩在 ~3 tok/s 且記憶體壓在 8–11.5 GB，已經非常驚豔。
3. **混合注意力 + Prefix Resume 很實用**：64K 上下文僅需 11.5 GB RAM，且多輪對話或 Agent 迴圈觸發 `resume` 時只需 `0.21 s` 就能從磁碟載回前綴狀態，大幅避開純 CPU Prefill 偏慢的痛點。
4. **後續計畫**：`Ternary-Bonsai-2-27B` 原生其實具備 0.46B Vision Tower（官方另提供 `mmproj-Q8_0.gguf` / `mmproj-BF16.gguf`），下一步將在 NVIDIA DGX Spark 上透過 PrismML CUDA 版 `llama.cpp` 測試新版 `PTQ1_0` + 多模態視覺能力。

---

## 參考連結

- 推論引擎：[opensetlabs/openset-llm](https://github.com/opensetlabs/openset-llm)
- 主模型：[prism-ml/Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)
- MTP 加速頭：[unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
