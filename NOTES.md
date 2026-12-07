# M2026C: Fast and Exact Cage Free-Energy Integration for van der Waals–Platteeuw Theory

別チャットで独立の方法論論文（**M2026C**）を執筆・データ拡充するための背景情報・実装の所在・定量的ベンチマーク結果の引き継ぎメモです。

---

## 1. 論文の動機と位置づけ

van der Waals–Platteeuw (vdWP) 統計熱力学理論は、ゲスト分子のケージ内配置自由エネルギー $f_c(T)$（あるいは Langmuir 定数 $C_c(T)$）さえ精度よく求められれば、包接水和物の相平衡・構造選択性・多重占有を極めて高精度かつ実用的に予測できる。しかし、従来の 1 殻球対称 Lennard-Jones–Devonshire (LJD) 近似は非球形分子・極性分子・$\sigma$-hole ハロゲン結合・プロトン無秩序・多重占有を扱えず、一方での全原子 6 次元直接積分（あるいは熱力学積分 MD）は計算コストが支配的ボトルネックになってきた。

本論文では、以下の 2 段階のアルゴリズム革新を体系化し、**全原子・周期境界 Ewald 静電相互作用・プロトン無秩序アンサンブル平均・多重占有**までを実用的な秒〜ミリ秒オーダーで計算できる統合フレームワーク（`vdwp.cage`）を提案・実証する：

1. **原アルゴリズム（未発表）の整理と課題の明確化**：温度非依存の 1 次元エネルギーヒストグラム（状態密度 $g(w)$）を事前計算・保存することで、任意温度 $T$ での $f_c(T), \langle w \rangle(T), C_v(T)$ を 1 次元ラプラス変換のみで即座に得る発想（旧 `CageIntegral/histogram.cpp`）。
2. **単一占有（剛体多原子・極性・$\sigma$-hole 分子）の抜本改良**：
   - **ゲスト非依存 3D ポテンシャル場事前分解**（$\Phi_{12}, \Phi_6, \Phi_{\text{elec}}$）＋滑らか有効距離変換（$s_{12} = \Phi_{12}^{-1/12}, s_6 = \Phi_6^{-1/6}$）＋3 次 B-spline 補間＋厳密 3D 周期境界 Ewald 静電和＋長距離分散補正（LRC）。
   - **SO(3) 一様 6 次元スクランブル Sobol 準モンテカルロ (QMC) ＋ 2 段階アダプティブ層化重点サンプリング**による不偏ヒストグラム $g(w)$ 構築と厳密な標準誤差評価。
3. **単原子ゲスト多重占有（$n = 2, 3, 4, \dots$）の高速解法（事前計算 3D 場の再利用）**：
   - **$n = 2$（同種 $A+A$・異種 $A+B$）**：**3D FFT 決定的厳密畳み込み**（$O(N^3 \log N)$、サンプリング誤差ゼロ、スペクトル収束）。
   - **$n = 2, 3, 4$（温度非依存 $g_n(W)$）**：**1 体ボルツマン場重要度サンプリング (IS-Histo)**（連続サブボクセルジッタリング＋3 次スプライン評価）。
   - **$n = 1 \to n_{\max}$ 高充填ラダー**：**1 体場ガイド付き逐次重要度サンプリング (SIS) ＋ 高速ベクトル化 MCMC リフレッシュ**。

---

## 2. 旧実装（`CageIntegral/histogram.cpp`）の精査で判明した問題点

比較対象となる従来の C++ 実装（`/Volumes/Caches/Dropbox/gitbox/CageIntegral/histogram.cpp`、`fvalue.py`、`histo2f.py`）の精査結果：

1. **オイラー角全数グリッドの爆発と極偏り**：空間格子 `0.20 Å` ごとに $40 \times 80 \times 80 = 256{,}000$ 配向を全数計算（3 次元剛体で 1 分子あたり 30 分〜数時間）。極（$\theta \approx 0, \pi$）に点が過剰集中し、さらに `itheta = 0..diva-1` の左端点則のため $\sin\theta$ 積分に微小バイアスがある。
2. **`energy < 0.0` 打ち切りによるタイトケージ欠損**：`energy < 0.0` の点しかヒストグラムに加えず、`emin < 0` で BFS 探索を打ち切るため、反発支配のタイトな 12 面体等でヒストグラムが空（0 点）になり $f_{12}$ が算出不能になる。
3. **静電・カットオフ・プロトン配置の粗さ**：単一プロトン配置スナップショット（136 分子立方体箱）との素朴な直接和（球対称カットオフなし・Ewald なし・LRC なし）で、箱角方向の人工異方性が入る。また TS-I 用の 15 面体（$5^{12}6^3$）が未整備だった。
4. **対称数・数値安定性**：`fvalue.py` で多原子分子の回転対称数が一律 `symm = 2` にハードコードされており、`histo2f.py` も log-sum-exp を使っていない。

---

## 3. 改良アルゴリズムの数学的定式化と設計

### 3.1 統計力学的規約（配置自由エネルギー）
古典剛体分子の運動エネルギー項（質量・慣性モーメント・プランク定数・回転対称数 $\sigma_{\text{rot}}$）は気相とケージ相で厳密に相殺するため、配向空間（$SO(3)$ または $S^2$）で規格化平均をとった配置分配関数・配置自由エネルギーを採用する：

$$Z_1(\beta) = \int_{V_{\text{cage}}} \left\langle e^{-\beta w(\mathbf{r}, \mathbf{\Omega})} \right\rangle_{\mathbf{\Omega}} d\mathbf{r} \quad [\text{m}^3], \qquad f_1^{\text{cfg}}(T) = -\frac{1}{\beta}\ln Z_1(\beta) \quad [\text{kJ/mol}]$$

多重占有（$n$ 個の単原子ゲスト）についても同様に：

$$Z_n(\beta) = \frac{1}{n!} \int_{V_{\text{cage}}^n} \exp\!\left( -\beta \sum_{i=1}^n w_1(\mathbf{r}_i) - \beta \sum_{1 \le i < j \le n} u(|\mathbf{r}_i - \mathbf{r}_j|) \right) d\mathbf{r}_1 \cdots d\mathbf{r}_n \quad [\text{m}^{3n}]$$

$$f_n^{\text{cfg}}(T) = -\frac{1}{\beta}\ln Z_n(\beta) \quad [\text{kJ/mol}], \qquad \Xi_c(T, \mu) = 1 + \sum_{n=1}^{n_{\max}} \exp\!\left[\beta\bigl(n\mu - f_n^{\text{cfg}}(T)\bigr)\right]$$

これにより、`vdwp.chempot.ideal_gas_chemical_potential(T, fugacity)` および `vdwp.ljd` と単一・多原子・多重占有すべてで完全整合し、回転対称数ミスも原理的に排除される。

### 3.2 ゲスト非依存 3D ポテンシャル場事前分解（`vdwp.cage.field`）
TIP4P/Ice 等の標準水モデルでは LJ サイトは酸素 O の 1 種のみであるため、任意の剛体多サイトゲストのエネルギーは次のように厳密分解できる：

$$w(\mathbf{r}, \mathbf{\Omega}) = \sum_{a \in \text{guest}} \left[ c_{12,a}\,\Phi_{12}(\mathbf{r}_a) - c_{6,a}\,\Phi_6(\mathbf{r}_a) + q_a\,\Phi_{\text{elec}}(\mathbf{r}_a) \right]$$

- **滑らか変換＋事前フィルタ 3 次 B-spline**：$\Phi_{12}, \Phi_6$ は水酸素近傍で急発散するため、直接補間ではなく有効距離表現
  $$s_{12}(\mathbf{r}) = \Phi_{12}(\mathbf{r})^{-1/12}, \qquad s_6(\mathbf{r}) = \Phi_6(\mathbf{r})^{-1/6}$$
  へ変換して保存し、`scipy.ndimage.spline_filter(..., order=3)` を一度だけ適用する。
- **厳密 3D 周期境界 Ewald 和**：グリッド立方体 $[-L, L]^3$ の最遠角（$\sqrt{3}L$）まで $\operatorname{erfc}(\alpha r) < 10^{-9}$ となるよう実空間取り込み半径 $R_{\text{real}} = \max(R_{\text{LJ}}, \sqrt{3}L + 4.4/\alpha)$ を自動確保し、逆空間は 3D 直積グリッドの分離可能性を利用した 1D 位相因子行列積（BLAS GEMM）で高速評価する。
- **単一ケージ内接球マスク**：グリッド立方体 $[-L, L]^3$ の 8 つの角（半径 $\sqrt{3}L$）が隣接ケージへ突き抜ける幾何学的アーティファクトを防ぐため、すべての積分・提案分布に厳密な内接球マスク $|\mathbf{r}| \le R_{\text{cav}} = \min(L, R_{\text{min,wall}} - 0.60\,\text{Å})$ を統一適用する（重要発見：マスク無しだと隣接ケージの角を拾い $0.2\text{–}0.5\,\text{kJ/mol}$ の系統バイアスが生じる）。
- **計算コスト**：1 配置あたり $O(N_{\text{site}} N_{\text{water}}) \to O(N_{\text{site}})$。LJ サイトと電荷サイトを分離評価し、$\sigma$-hole 仮想サイト（EP）等の非 LJ サイトは LJ 補間をスキップする。

### 3.3 6D スクランブル Sobol QMC ＋ 2 段階アダプティブ層化ヒストグラム（`vdwp.cage.integrator`）
- 並進 3D ＋ 回転（単原子 0D / 直線分子 $S^2$ 2D / 非直線剛体 $SO(3)$ 四元数 Shoemake 法 3D）を独立な $R$ 本のスクランブル Sobol 列（各ボクセルへ Cranley–Patterson ランダムシフト適用）でサンプリング。
- **Stage 1（大域粗探索）**：球内ボクセル全体を走査し各ボクセルの $w_{\min}(v)$ を把握。
- **Stage 2（適応的重点細分化）**：$w_{\min}(v) \le w_{\text{global min}} + \Delta w_{\text{act}}$（既定 $25\,\text{kJ/mol}$）の活性ボクセル群のみ高密度再評価し、非活性ボクセルの Stage 1 寄与と厳密体積比で合成（**不偏・バイアスゼロ**）。$w \ge 0$ を捨てないためタイトな 12 面体も算出可能。

### 3.4 単原子多重占有 3 手法（`vdwp.cage.multi_occupancy`）
1. **3D FFT 畳み込み（$n=2$、同種 $A+A$・異種 $A+B$）**：
   $$Z_{AB}(\beta) = \frac{1}{s_{\text{sym}}} \iint \rho_A(\mathbf{r}_1)\, K_{AB,\beta}(\mathbf{r}_1 - \mathbf{r}_2)\, \rho_B(\mathbf{r}_2)\, d\mathbf{r}_1\, d\mathbf{r}_2$$
   $N_{\text{pad}} \ge 2N - 1$ ゼロパディング実数 FFT（`rfftn`/`irfftn`）で循環エイリアシング完全除去。$O(N^6) \to O(N^3\log N)$、サンプリング誤差ゼロ、2 体周辺密度分布および厳密平均エネルギー $\langle W_2 \rangle$ も同時取得。ケージ内接球内で境界が滑らかに 0 へ落ちるため、格子間隔 $h$ に対して**スペクトル（指数的）収束**を示す。
2. **1 体ボルツマン場重要度サンプリング・ヒストグラム（IS-Histo, $n \ge 2$）**：高温側参照温度 $T_0 = 600\,\text{K}$ の 1 体分布 $p_0(\mathbf{r}) \propto e^{-\beta_0 w_1(\mathbf{r})}$ から連続サブボクセルジッタリング付きで $n$ 粒子を独立提案し、対数重み空間で温度非依存の 1 次元ヒストグラム $g_n(W)$ を構築。
3. **1 体場ガイド付き逐次重要度サンプリング＋高速 MCMC（SIS, $n = 1 \to n_{\max}$）**：$Z_1 \to Z_2 \to \dots \to Z_{n_{\max}}$ を 1 粒子ずつ挿入・系統リサンプリングし、事前計算 3D 場上のベクトル化 Metropolis 移動でアンサンブルを平衡化しながら全ラダーを 1 スイープで算出。

---

## 4. 実装とテストの所在

アルゴリズム本体はすでに汎用ライブラリ **`/Volumes/Caches/Dropbox/gitbox/vdwp`** 内に PEP 561 型付きパッケージ **`vdwp.cage`** として実装・テスト済みである（`genice2` はオプション依存 `vdwp[cage]` として遅延インポート）。

- `/Volumes/Caches/Dropbox/gitbox/vdwp/vdwp/cage/__init__.py`
- `/Volumes/Caches/Dropbox/gitbox/vdwp/vdwp/cage/molecules.py`（剛体多サイト分子、`CH4`, `Br2_LJ`, `Br2_EP`, `CO2_EPM2`, `CH3Br_OPLS`）
- `/Volumes/Caches/Dropbox/gitbox/vdwp/vdwp/cage/lattice.py`（`GenIce2` による TIP4P/Ice 格子生成・12/14/15/16 面体抽出；Abascal et al. 2005 厳密形状 $d_{\text{OM}} = 0.1577\,\text{Å}$、`vdwp.crystals` 273 K / 5 MPa 密度整合）
- `/Volumes/Caches/Dropbox/gitbox/vdwp/vdwp/cage/field.py`（3D ポテンシャル場事前分解・厳密 Ewald・`.npz` 保存復元）
- `/Volumes/Caches/Dropbox/gitbox/vdwp/vdwp/cage/integrator.py`（6D Sobol QMC 2 段階層化ヒストグラム積分・複数プロトン配置合成）
- `/Volumes/Caches/Dropbox/gitbox/vdwp/vdwp/cage/multi_occupancy.py`（3D FFT / IS-Histo / SIS / 多重占有大分配関数）
- `/Volumes/Caches/Dropbox/gitbox/vdwp/tests/test_cage_integral.py`（全 8 件パス確認済み）
- 今回実行した $\text{H}_2$ 多重占有ベンチマークスクリプト＆生データ：
  - スクリプト：`/Users/matto/.gemini/antigravity/brain/34af1a49-c9c4-4b65-b650-09d343d5e520/scratch/bench_h2_multi.py`
  - 生 JSON：`/Users/matto/.gemini/antigravity/brain/34af1a49-c9c4-4b65-b650-09d343d5e520/scratch/bench_h2_multi_results.json`

> **仮想環境ポリシー**：Dropbox 共有フォルダ内には `.venv` を作らず、`UV_PROJECT_ENVIRONMENT=$HOME/.local/share/venvs/<Project>` のように Dropbox 外へ配置する運用。

---

## 5. 取得済みの主要検証・ベンチマークデータ

実行環境：Apple Silicon Mac、Python 3.14.3、NumPy 2.5.5、SciPy 1.18.1、GenIce2 2.2.13.3（単一プロセス NumPy/SciPy 実行）。

### 5.1 3D ポテンシャル場＆単一占有の精度・速度（TS-I 15 面体・4 ケージ一括, $T = 273.15\,\text{K}$）
- **Ewald $\alpha$ 不変性**（$\alpha = 0.32$ vs $0.40\,\text{Å}^{-1}$）：空間偏差 $\text{std} = 5.30 \times 10^{-7}\,\text{kJ/(mol}\cdot e)$、最大偏差 $4.37 \times 10^{-6}\,\text{kJ/(mol}\cdot e)$。
- **滑らか変換 3 次 B-spline 補間誤差（vs 厳密直接和＋Ewald和, $h = 0.10\,\text{Å}$, $w < +20\,\text{kJ/mol}$）**：
  - `CH4_MT2022`：RMS $= 4.01 \times 10^{-5}$、max $= 2.59 \times 10^{-4}\,\text{kJ/mol}$
  - `Br2_LJ`：RMS $= 2.96 \times 10^{-4}$、max $= 2.50 \times 10^{-3}\,\text{kJ/mol}$
  - `Br2_EP`（4 サイト $\sigma$-hole）：RMS $= 3.03 \times 10^{-4}$、max $= 2.86 \times 10^{-3}\,\text{kJ/mol}$
  - `CO2_EPM2`：RMS $= 1.53 \times 10^{-4}$、max $= 1.80 \times 10^{-3}\,\text{kJ/mol}$
  - `CH3Br_OPLS`（5 サイト極性）：RMS $= 1.84 \times 10^{-4}$、max $= 9.00 \times 10^{-4}\,\text{kJ/mol}$
- **4 ケージ（12/14/15/16 面体）積分時間**（旧 C++ は 3D 剛体で 1 ケージ 30 分超）：`CH4` 2.02 s、`Br2_LJ` 3.29 s、`Br2_EP` 15.73 s（選択サイト最適化前）。タイトな 12 面体中の $\text{Br}_2$（$f_{12} \approx 204.8\,\text{kJ/mol}$）も欠損なし。

### 5.2 $\text{H}_2$ 多重占有（CS-II 16 面体 $5^{12}6^4$, $T = 250\,\text{K}$）

#### (a) 3D FFT 格子間隔収束（$n=2$, スペクトル収束の実証）
| 格子間隔 $h$ [Å] | 格子点数 | 場構築時間 [s] | FFT 時間 [ms] | $f_1^{\text{cfg}}$ [kJ/mol] | $f_2^{\text{cfg}}$ [kJ/mol] |
| :-: | :-: | :-: | :-: | :-: | :-: |
| 0.20 | $41^3$ | 2.41 | **19.4** | 130.98985 | 266.80877 |
| 0.15 | $55^3$ | 4.92 | **85.6** | 130.98986 | 266.80879 |
| 0.10 | $81^3$ | 14.64 | 236.0 | 130.98986 | 266.80879 |
| 0.08 | $101^3$ | 27.34 | 587.2 | 130.98986 | 266.80879 |

- $h = 0.20\,\text{Å}$（19.4 ms）ですでに誤差 **$2 \times 10^{-5}\,\text{kJ/mol}$**、$h = 0.15\,\text{Å}$ 以上で有効数字 8 桁完全一致。

#### (b) 高精度リファレンス値（CS-II 16 面体, $h = 0.10\,\text{Å}$, $T = 250\,\text{K}$）
- $n = 2$（FFT 厳密値）：$f_2^{\text{ref}} = 266.80879\,\text{kJ/mol}$
- $n = 3$：IS-Histo（$4.19\text{M}$ 点, 7.65 s）$= 407.1903 \pm 0.0094$ / SIS（$262\text{k}$ 粒子）$= 407.2439 \pm 0.0201$ → 統合参照値 **$407.2000\,\text{kJ/mol}$**
- $n = 4$：IS-Histo（$4.19\text{M}$ 点, 10.38 s）$= 551.8066 \pm 0.0490$ / SIS（$262\text{k}$ 粒子, $n=1\dots 4$ 計 6.73 s）$= 551.9220 \pm 0.0495$ → 統合参照値 **$551.8638\,\text{kJ/mol}$**

#### (c) 手法別 精度 vs 計算時間比較（$T = 250\,\text{K}$, $R = 8$ 反復）
| 占有数 $n$ | 手法 | 総サンプル / 粒子数 | 計算時間 [s] | $f_n^{\text{cfg}} \pm \text{SE}$ [kJ/mol] | 参照値との差 [kJ/mol] | 備考 |
| :-: | :--- | :---: | :-: | :---: | :-: | :--- |
| **2** | **3D FFT ($h=0.20$)** | $41^3$ 格子 | **0.019** | **266.8088** (誤差 0) | **$-0.00002$** | 決定的・厳密 |
| 2 | Naive 一様 MC | $5.24 \times 10^5$ | 0.604 | $266.8019 \pm 0.0474$ | $-0.0069$ | 3D 場利用 |
| 2 | Naive 一様 MC | $2.10 \times 10^6$ | 2.192 | $266.8240 \pm 0.0255$ | $+0.0152$ | |
| 2 | **IS-Histo** | $5.24 \times 10^5$ | 0.639 | $266.8157 \pm 0.0053$ | $+0.0069$ | 温度非依存 $g_2$ |
| 2 | **IS-Histo** | $2.10 \times 10^6$ | 2.485 | $266.8055 \pm 0.0013$ | $-0.0033$ | SE は Naive の 1/20 |
| 2 | **SIS** | $4096 \times 8$ | 0.652* | $266.8163 \pm 0.0100$ | $+0.0075$ | *n=1..4 合計時間 |
| **3** | Naive 一様 MC | $5.24 \times 10^5$ | 0.837 | $407.403 \pm 0.463$ | $+0.203$ | |
| 3 | Naive 一様 MC | $2.10 \times 10^6$ | 3.419 | $407.537 \pm 0.229$ | $+0.337$ | |
| 3 | **IS-Histo** | $5.24 \times 10^5$ | 0.964 | $407.173 \pm 0.013$ | $-0.027$ | 温度非依存 $g_3$ |
| 3 | **IS-Histo** | $2.10 \times 10^6$ | 3.753 | $407.195 \pm 0.013$ | $-0.005$ | 誤差は Naive の 1/60 |
| 3 | **SIS** | $4096 \times 8$ | 0.652* | $407.293 \pm 0.067$ | $+0.093$ | ESS $= 4.3\%$ |
| 3 | **SIS** | $16384 \times 8$ | 2.527* | $407.258 \pm 0.037$ | $+0.058$ | ESS $= 4.4\%$ |
| **4** | Naive 一様 MC | $5.24 \times 10^5$ | 1.136 | $556.95 \pm 3.29$ | **$+5.08$** | 大きく破綻 |
| 4 | Naive 一様 MC | $2.10 \times 10^6$ | 4.721 | $556.82 \pm 1.67$ | **$+4.96$** | 4.7 s でも 5 kJ/mol ズレ |
| 4 | **IS-Histo** | $5.24 \times 10^5$ | 1.306 | $551.60 \pm 0.20$ | $-0.260$ | 温度非依存 $g_4$ |
| 4 | **IS-Histo** | $2.10 \times 10^6$ | 5.202 | $551.94 \pm 0.07$ | **$+0.080$** | Naive 比 60 倍高精度 |
| 4 | **SIS** | $1024 \times 8$ | **0.191*** | $551.85 \pm 0.27$ | $-0.013$ | 0.2 秒で全ラダー |
| 4 | **SIS** | $4096 \times 8$ | **0.652*** | $551.94 \pm 0.15$ | $+0.077$ | ESS $= 0.91\%$ |
| 4 | **SIS** | $16384 \times 8$ | 2.527* | $552.00 \pm 0.08$ | $+0.141$ | ESS $= 0.88\%$ |

#### (d) タイトな二重占有での 3D FFT の圧倒的優位性（$T = 250\,\text{K}$）
- **CS-II 12 面体中の $\text{H}_2 + \text{H}_2$**：
  - **3D FFT ($h=0.10$)**：**$289.4397\,\text{kJ/mol}$（99.4 ms・誤差 0）**
  - IS-Histo ($2.1\text{M}$, 2.39 s)：$289.4528 \pm 0.0363$（差 $+0.013$）
  - Naive MC ($2.1\text{M}$, 2.12 s)：$289.2489 \pm 0.1474$（差 $-0.191$）
  - SIS ($16\text{k}\times 8$, 0.16 s)：$289.0639 \pm 0.3070$（ESS $= 0.06\%$）
- **CS-II 16 面体中の $\text{CH}_4 + \text{CH}_4$（超タイト二重占有）**：
  - **3D FFT ($h=0.10$)**：**$282.0708\,\text{kJ/mol}$（199 ms・誤差 0）**
  - IS-Histo ($524\text{k}$, 0.65 s)：$281.41 \pm 0.67$ / SIS：$285.6 \pm 8.2$（衝突棄却で MC 系は困難だが FFT は厳密）
- **CS-II 16 面体中の異種二重占有 $\text{CH}_4 + \text{H}_2$**：
  - **3D FFT**：$262.1161\,\text{kJ/mol}$（238 ms） vs IS-Histo：$262.1249 \pm 0.0184$（差 $+0.0089\,\text{kJ/mol}$）

#### (e) 単一事前計算ヒストグラム $g_n(W)$ からの多温度再重み付け（$T = 100\text{–}300\,\text{K}$, $M=2.1\text{M}$）
- 3 本のヒストグラム（$n = 2, 3, 4$）の 1 温度評価時間：**合計 0.58 ms**（温度スイープは実質ゼロコスト）。
- 精度検証（vs FFT ($n=2$) / SIS ($n=3, 4$)）：
  - $n = 2$：$100\text{–}300\,\text{K}$ 全域で差 **$0.0002\text{–}0.0042\,\text{kJ/mol}$**（SE $\le 0.0015$）。
  - $n = 3$：$100\text{–}300\,\text{K}$ 全域で差 **$0.007\text{–}0.056\,\text{kJ/mol}$**（SE $\approx 0.013$）。
  - $n = 4$：$150\text{–}300\,\text{K}$ で差 **$0.07\text{–}0.16\,\text{kJ/mol}$**（SE 範囲内）。一方 $T = 100\,\text{K}$ では提案温度 $T_0 = 600\,\text{K}$ からの乖離により $+0.63 \pm 0.25\,\text{kJ/mol}$ のテール不足が出始めるため、極低温高充填では $T_0$ を下げるか SIS（あるいは複数 $T_0$ 混合の多温度ヒストグラム / MBAR）を用いる指針が明確に得られた。

---

## 6. M2026C 論文の推奨構成・今後追加したい検証

1. **Introduction**：vdWP 理論の実用性・精密化のボトルネックとしての $f_n(T)$ 計算（LJD 近似の限界 vs 全原子 MD/TI のコスト）。
2. **Methods**：
   - 温度非依存 1D ヒストグラム事前計算の原コンセプト（旧 BFS オイラー角法）とその限界
   - ゲスト非依存 3D ポテンシャル場分解＋滑らか有効距離変換＋厳密 Ewald＋内接球マスク
   - 6D スクランブル Sobol QMC 2 段階層化積分（単一占有・多原子・極性・$\sigma$-hole 分子）
   - 単原子多重占有の 3 手法（3D FFT 決定的畳み込み・IS-Histo・SIS＋高速場 MCMC）
3. **Verification & Benchmarks（追加すると強い実験）**：
   - 旧 `CageIntegral/histogram.cpp`（直接ペア和＋オイラー角 BFS）と新 `vdwp.cage` の実測時間比較（$\text{CH}_4$, $\text{CO}_2$, $\text{Br}_2$, $\text{THF}$ / $\text{CH}_3\text{Br}$ で 100〜1000 倍高速化を直接プロット）
   - プロトン無秩序アンサンブルサイズ依存性（$M = 1, 4, 8, 16$ ケージで極性分子 vs 無極性分子の分散を定量化）
   - $\text{H}_2$ 多重占有（本メモの Table 5.2 をベースに、$\text{H}_2$ ハイドレート CS-II の圧力–占有数等温線や sH $5^{12}6^8$ での $n=1\dots 6$ も追加）
   - 3D FFT の副産物である 2 体周辺密度分布（`marginal_density_b`）の可視化（例：CS-II 16 面体中の $\text{H}_2+\text{H}_2$ や $\text{CH}_4+\text{H}_2$ の空間分布）
4. **Discussion & Software Availability**：`vdwp` ライブラリ（`vdwp.cage`）の公開と、`BrCH`（実在 $\text{Br}_2$・ハロゲン化炭素 Phase Change Agent 探索）等の応用展望。
