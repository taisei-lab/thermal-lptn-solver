# thermal-lptn-solver

GUI-based Lumped Parameter Thermal Network (LPTN) solver in Python

熱回路網法（集中定数モデル）による非定常熱解析を、マウス操作で行えるデスクトップアプリです。
部品をノード、熱の通り道をリンク（熱抵抗）として描き、各ノードの温度の時間変化を計算します。

## 主な機能

- キャンバス上でのノード・リンクの作成と編集
- 熱抵抗の直接入力、または断面積・長さ・材料からの自動計算
- 接触熱抵抗と、異方性材料（X/Y/Z 方向の熱伝導率）への対応
- 温度の時間変化グラフと、時刻スライダーに連動するカラーマップ
- モデルの保存・読込（JSON）と、解析結果の CSV 出力

## 必要環境とインストール

Python 3 と Tkinter が必要です（Tkinter は Windows 版の公式 Python に標準で含まれます）。

```
git clone https://github.com/taisei-lab/thermal-lptn-solver.git
cd thermal-lptn-solver
pip install -r requirements.txt
python thermal-lptn-solver.py
```

## 使い方

| 操作 | 動作 |
|---|---|
| 何もない場所を左クリック | ノードを追加 |
| ノードを左ドラッグ | ノードを移動 |
| ノードから別のノードへ右ドラッグ | リンクを作成 |
| ノード・リンク・材料をダブルクリック | 設定を編集 |
| Delete / BackSpace | 選択中のノード・リンクを削除 |

1. ノードを配置し、発熱量・体積・材料を設定します。少なくとも1つのノードに固定温度（周囲温度など）が必要です。
2. ノード間をリンクでつなぎ、熱抵抗を設定します。
3. 解析時間と時間刻み dt を入力し、「解析実行」を押します。

解析後にモデルを変更すると、古い結果は消去されます。もう一度「解析実行」を押してください。

すぐに試すには、「読込」から [examples/heatsink.json](examples/heatsink.json) を開いて解析を実行してください。
20 W の発熱体をヒートシンクで冷やす例です。

## 計算方法

各ノードの熱収支を、後退オイラー法（陰解法）で時間積分します。

$$C_i \frac{dT_i}{dt} = P_i + \sum_j \frac{T_j - T_i}{R_{ij}}, \qquad C_i = \rho_i c_{p,i} V_i$$

形状から求める熱抵抗は、両側の材料と接触面の直列和です。

$$R = \frac{L_1}{k_1 A} + \frac{R_c}{A} + \frac{L_2}{k_2 A}$$

材料物性と熱抵抗は温度によらず一定とします。放射や温度依存の対流は、等価な熱抵抗に換算して入力してください。

## テスト

計算コアは [lptn_core.py](lptn_core.py) に分離しており、解析解との比較などのテストを実行できます。

```
python -m unittest discover -s tests
```
