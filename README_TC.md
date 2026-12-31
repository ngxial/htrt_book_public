<p align="center">
  <img src="Heterogeneous_Distributed_Ray_Tracing.png"
       alt="異質分散式 Ray Tracing — Heterogeneous Distributed Ray Tracing，書籍封面"
       width="320">
</p>

<p align="center"><a href="README.md">English</a> · <b>繁體中文</b></p>

# 異質分散式 Ray Tracing — Heterogeneous Distributed Ray Tracing

**異質分散式光線追蹤**：一套橫跨 Apple Metal、NVIDIA CUDA 與 Jetson Orin Nano
的分散式路徑追蹤算圖系統。本 repo 是書籍《異質分散式 Ray Tracing — Using
Cornell Box as Example》（Ray Chang, 2026）的隨書程式碼。

> **異質分散式 Ray Tracing — Using Cornell Box as Example**
> Ray Chang，2026

關鍵字：光線追蹤、路徑追蹤、分散式算圖、異質運算、分散式光線追蹤、
光跡追蹤、分散式光跡追蹤、異質分散式光跡追蹤、Cornell Box、Metal、CUDA、Jetson。

---

## 這裡的「分散式」是哪一種

> ⚠️ **術語說明。** 英文的 "distributed ray tracing" 與 "distribution ray
> tracing" 通常指的是 Cook、Porter 與 Carpenter 在 1984 年提出的技術——用來做
> 軟陰影、景深與動態模糊。那套方法現在多半改稱 **stochastic ray tracing**，
> 正是為了避開這個歧義。
>
> **本專案是另一個意思**：把**分散式運算**套用到光線追蹤上，讓算圖工作分散到
> 多台 GPU 架構各不相同的機器上執行。比較貼近的說法是分散式算圖
> （distributed rendering）、算圖農場（render farm）、異質多 GPU 路徑追蹤。

---

## 概觀

三個 GPU 平台，同一套算圖器：

| 節點 | 平台 | 角色 |
|------|------|------|
| Mac mini M4 | Apple Metal (MSL) | master ＋ 本機 Metal worker |
| Windows PC / GTX 1060 | NVIDIA CUDA | 遠端 CUDA worker |
| NVIDIA Jetson Orin Nano | NVIDIA CUDA（嵌入式） | 遠端 CUDA worker |

系統以 Monte Carlo 路徑追蹤算出一個 Cornell Box，把畫面切成 48 個圖塊
（每塊 100×100 像素，實際算 116×116，含 8 像素的重疊邊界），透過 TCP 上的
自訂 TLV 二進位協定，**依需求**分派給當下連上的任何 worker。

---

## 目錄結構

```
├── DistributedRayTracingCS660.xcodeproj/   Xcode 專案（macOS）
│
├── RayTracingCS660/              macOS master ＋ Metal worker
│   ├── aabb.metal                GPU kernel：BVH 走訪 ＋ 路徑追蹤
│   ├── ray_intersection.metal    射線對球／AABB／三角形的相交
│   ├── MetalViewController.m/h   Metal 主控
│   ├── NetworkServer.m/h         TCP 伺服器 ＋ TLV 封包處理
│   ├── TaskManager.m/h           圖塊任務佇列分派
│   ├── WorkerConnection.m/h      worker 連線管理
│   ├── JsonMessage.m/h           場景二進位序列化
│   ├── Uniforms.m/h              場景結構、OBJ 載入器、BVH 建構
│   ├── Task.m/h, TileInfo.m/h    圖塊任務定義與中繼資料
│   └── earth_map.raw             2048×1024 RGB 地球貼圖
│
├── Windows/raytracing2/          Windows CUDA worker（Visual Studio 2019）
│   ├── cornell_win.cu            CUDA kernel ＋ TCP client
│   ├── raytracing_vs2019.sln     方案檔
│   ├── raytracing_vs2019.vcxproj 專案檔
│   ├── json.hpp                  nlohmann/json 3.11.2（內含）
│   └── earth_map.raw             同一份貼圖，從工作目錄讀取
│
├── cuda worker/raytrace2/        Jetson Orin Nano CUDA worker
│   ├── cornell_jetson.cu         CUDA kernel ＋ TCP client
│   ├── Makefile                  make SCENE_MODE=n、make modes、make asserts
│   ├── stb_image.h               stb（內含）
│   ├── stb_image_write.h         stb（內含）
│   ├── tiny_gltf.h               tinygltf（內含）
│   └── earth_map.raw             同一份貼圖，執行前複製到 /tmp
│
└── appendix_demo/                附錄 D 使用的故障注入測試工具
    ├── demo_gen.py               由出貨版產生 demo 版
    ├── D8_apply.py               套用 D-8 的 per-worker 小計修正
    ├── MetalViewController_cur.m  demo 版所依據的出貨版原始檔
    └── MetalViewController_Claude.m  產生出來的 demo 版
```

上面列的是書中會討論到的檔案。專案另外還會編譯 SwiftUI 的應用程式外殼
（`RayTracingCS660App.swift`、`ContentView.swift`）、一個顯示用的著色器
（`Shader.metal`），以及三個小輔助類別（`Renderer`、`Ray`、`Sphere`）——
這些都不涉及書裡講解的演算法。

`RayTracingCS660Tests/` 與 `RayTracingCS660UITests/` 是 Xcode 開新專案時自動
產生的樣板，測試本體是空的，所以跑起來必過但什麼也沒測。這套算圖器真正的
測試材料是書中附錄 D 的 T 系列與 P 系列案例——那些是對三台實體機器手動執行的，
本來就無法寫成 XCTest 單元測試。

> 檔名與 target 名稱裡的 `CS660` 只是這個 Xcode 專案從一開始的命名，
> 對讀者不帶任何意義。

三份 `earth_map.raw` 是位元完全相同的，而且是刻意的：每個平台都從自己的目錄
讀貼圖，讀者只想建其中一個節點時不必去拿另外兩個。Git 對相同內容只存一份
blob，所以這三份在 repo 裡只佔一份的空間。

---

## 建置需求

### macOS master ＋ Metal worker

- macOS 15 以上、Xcode 16 以上
- 建議 Apple Silicon（開發機為 M4）

開啟 `DistributedRayTracingCS660.xcodeproj` 直接建置。

本專案使用 Xcode 的同步資料夾群組（synchronized folder group），
`RayTracingCS660/` 裡的每個檔案都會自動納入，專案檔裡沒有需要維護的檔案清單。
只有一個檔刻意透過 `membershipExceptions` 排除：`ray_intersection.metal`，
因為 `aabb.metal` 會 `#include` 它——若再被當成獨立編譯單元，裡面每個符號
都會重複定義。

### Windows CUDA worker

- Windows 10/11、Visual Studio 2019（toolset v142）以上
- CUDA Toolkit 12.x，一張 NVIDIA GPU（實測機為 GTX 1060 6 GB）

開啟 `Windows/raytracing2/raytracing_vs2019.sln`。輸出的執行檔是
`hdraytracing.exe`——專案把 `<ProjectName>` 寫死了，所以檔名不會跟著
`.vcxproj` 走。

**建置之前**請檢查 Debug 組態裡的 `<ExternalIncludePath>`：它指向
*Programming in Parallel with CUDA* 的 include 目錄在開發機上的位置。
請改成你自己的路徑，或直接把那一行刪掉。

### Jetson Orin Nano worker

- Jetson Orin Nano、JetPack 6.x、CUDA 12.x、GCC 11

```bash
cd "cuda worker/raytrace2"
make                    # release 建置，SCENE_MODE=1
make SCENE_MODE=4       # 指定場景
make modes              # 四種場景模式全部編譯，不連結
make asserts            # 帶 assertion 的 debug 建置
cp earth_map.raw /tmp/  # worker 讀的是 /tmp/earth_map.raw
./cornell_jetson
```

要在同一塊板子上跑多個 worker，把執行檔啟動多次即可——每個行程都是獨立的
TCP client，而 master 是**依需求**派發圖塊，所以 N 個行程就是分走 N 份佇列：

```bash
for i in 1 2 3 4; do ./cornell_jetson > worker_$i.log 2>&1 & done
```

在 Orin Nano 上有效範圍大約是 2 到 4 個；再多就會互相搶同一批 SM，
圖塊吞吐量不會再提升。

> **注意。** Makefile 會把建好的執行檔複製到 `$(DEPLOY_DIR)`，而它的值是
> `../../Linux`——**在本 repo 之外**。那是衍生來源模板的遺留設定。
> 若希望它留在目錄樹內，把 Makefile 開頭改成 `DEPLOY_DIR := ./bin`。

這份 Makefile 衍生自 CUDA 那本書範例所用的通用模板；改了哪些、為什麼改，
逐條列在檔案最下方。

---

## 執行之前

### 1. 設定 master 的位址

兩個 worker 的伺服器位址都是**編譯期寫死**的。`main()` 不接受任何參數，
所以無法用命令列傳入：

| 檔案 | 要改的地方 |
|------|-----------|
| `Windows/raytracing2/cornell_win.cu` | `#define SERVER_IP` |
| `cuda worker/raytrace2/cornell_jetson.cu` | `#define SERVER_IP` |

兩邊都改成執行 macOS master 那台機器的位址，然後重新編譯。

### 2. 把地球貼圖放到各平台會去讀的位置

| 平台 | 程式讀的路徑 | 你要做的事 |
|------|-------------|-----------|
| macOS | app bundle 資源 | 不用做——Xcode 會自動打包 |
| Windows | 工作目錄下的 `earth_map.raw` | 從專案目錄執行 |
| Jetson | `/tmp/earth_map.raw` | `cp earth_map.raw /tmp/` |

### 3. 只有場景模式 4 需要——自行取得馬的網格

`horse.obj` **不包含在本 repo 內**。它是第三方的掃描資料，僅可用於非商業用途，
著作權仍歸其創作者所有，因此不適合隨一本書散布。場景模式 1–3 不需要它。

**出處。** Georgia Institute of Technology 的 Large Geometric Models Archive
（Greg Turk 與 Brendan Mullins 維護）；該網格由 Cyberware, Inc. 以多張
range image 組成。模型頁面：

> https://sites.cc.gatech.edu/projects/large_models/horse.html

⚠️ 截至 2026 年 12 月，**該 archive 自己的下載連結是壞的**——頁面上仍指向
`www-static.cc.gatech.edu`，而那個主機已無法解析。頁面本身已搬到
`sites.cc.gatech.edu`。

**可用的鏡像。** Princeton 的 Suggestive Contour gallery 存有同一個模型，
並註明來源為 Georgia Tech 的 archive：

> https://gfx.cs.princeton.edu/proj/sugcon/models/horse.ply

★ 它標示的是 **96,964** 個面，與 archive 的 96,966 差 2——應是再匯出時少了
兩個退化面。算圖結果相同，只是數字與書上引用的不一致。

**取得之後。** 用 MeshLab、`assimp export` 或 Open3D 把 `.ply` 轉成
Wavefront OBJ，命名為 `horse.obj`，放進 `RayTracingCS660/` 即可。由於這個
Xcode 專案採用同步資料夾群組，**這就是全部的步驟**——不需要
「Add Files to project」那一道手續，Xcode 下次建置時會自動收錄並打包。

> ⚠️ **失敗是靜默的。** 若 `horse.obj` 不存在，載入器讀到的是 nil 字串，
> 迭代 0 行，加入 0 個三角形。模式 4 接著會算出一個正確但**沒有馬**的
> Cornell Box，而且不印任何警告。如果你看到模式 4 跑得好好的卻沒有馬，
> 原因就在這裡。

載入器預期的是 Georgia Tech 的那一份網格：96,966 個三角形、48,485 個頂點。
`Uniforms.m` 裡的擺位（90 度旋轉、`scale = 1500`，以及接著的平移）是針對
那個模型的座標範圍調出來的，換成別的馬會跑到錯的位置或錯的大小。

---

## 場景模式

`SCENE_MODE` 決定場景內容。在 Jetson 上它是 make 變數；其他平台上是
`#define`，而且**每個節點的 kernel 都必須設成同一個值**——master 與 worker
對場景的認知不一致時，算出來的圖塊無法合成。

| 模式 | 場景內容 | 章節 | 需要 `horse.obj` |
|------|---------|------|-----------------|
| 1 | 空的 Cornell Box | 第 3 章 | 否 |
| 2 | ＋ 地球（介電質）＋ 金屬球 | 第 4 章 | 否 |
| 3 | ＋ 矮箱 ＋ 高箱 | 第 5 章 | 否 |
| 4 | ＋ 96,966 個三角形的馬，BVH 加速 | 第 6 章 | **是** |

---

## 技術重點

- **動態圖塊佇列**——48 個圖塊依需求派發，不預先切分，所以較慢的 worker
  自然就少拿幾塊
- **TLV 二進位協定**——固定 12 位元組標頭（magic、type、length），big-endian，
  酬載是原始 float
- **統一的 PCG32 種子策略**——三個平台用同一套做法，這正是圖塊接縫消失的原因
- **116×116 重疊邊界**——每塊多算 8 像素邊框，合成時才不會有縫
- **BVH**——對 96,966 個三角形提供 O(log n) 的走訪
- **OIDN**——Intel Open Image Denoise 作為後處理降噪（未隨 repo 散布）

---

## 素材來源

| 素材 | 出處 | 是否隨 repo 散布 |
|------|------|-----------------|
| `earth_map.raw` | 衍生自 NASA Blue Marble（`world.topo.bathy.200402.3x5400x2700.jpg`），NASA Earth Observatory | 是 |
| `horse.obj` | Large Geometric Models Archive，Georgia Institute of Technology（Greg Turk、Brendan Mullins）；原始掃描由 Cyberware, Inc. 以多張 range image 組成。僅限非商業用途，著作權歸創作者 | **否——請自行取得** |
| Cornell Box 幾何與反射率資料 | Cornell University Program of Computer Graphics | 幾何資料寫在原始碼內 |

---

## 授權

本 repo 中由作者撰寫的程式碼採 MIT 授權 —— Copyright (c) 2026 Ray Chang。
見 [LICENSE](LICENSE)。

第三方程式碼與資料各有其授權條款，見
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

引用本專案時：

```
Ray Chang, "異質分散式 Ray Tracing — Using Cornell Box as Example", 2026.
https://github.com/ngxial/htrt_book_public
```

---

## 相關

- 本書：《異質分散式 Ray Tracing — Using Cornell Box as Example》（繁體中文，2026）
- 前作：《像素背後》— 電腦圖學用得上的微積分
  (A Working Calculus for Computer Graphics)
- 英文版：籌備中
