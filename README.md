# entanglement-swapping-chain

IBM Quantum の実機（ibm_kingston）で、エンタングルメントスワッピングを最大48回つなぎ、両端に残る量子もつれ（|Φ+⟩ への忠実度と CHSH の S 値）を測ったコードとデータです。

Qiita の記事「量子もつれは何回中継できるのか？ IBM の量子コンピュータで48回までつないでみた」の検証に使いました。結果の数値は [RESULTS.md](RESULTS.md) にあります。

## 記事との用語の対応

| コードとデータでの呼び名 | 記事での呼び名 |
|---|---|
| post | 後から補正 |
| dyn | その場で補正（動的回路） |
| wait | 待たせるだけの対照実験 |
| n、n_swaps | 中継回数 |
| 鎖（chain） | 一本道 |

## 使い方

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt

# ノイズ付きシミュレーション（ibm_kingston の較正スナップショット。大きい n は stabilizer 法）
.venv/bin/python src/run_experiment.py --backend fake_kingston --swaps 0,1,2,4,8,16,24,32,42 --dyn-swaps 1,8,24 --method stabilizer
.venv/bin/python src/analyze.py data/<出力ディレクトリ>

# 実機（IBM Quantum のアカウントを QiskitRuntimeService.save_account で保存しておく）
# --submit を付けるまでは、回路数と実行時間の見積もりを表示するだけで投入しない
.venv/bin/python src/run_experiment.py --backend ibm_kingston --swaps 0,1,2,4,8 --dyn-swaps 1,4 --shots 500
```

## ファイル

| ファイル | 内容 |
|---|---|
| `src/swapchain.py` | 回路の生成（post / dyn / wait）と解析（忠実度、CHSH、相関ごとのフィット） |
| `src/run_experiment.py` | 鎖の探索、投入前の検査、実行、生データの保存。`--fetch` で投入済みジョブの結果を取り直す |
| `src/analyze.py` | 表とグラフ |
| `src/timing.py` | 実機の `scheduler_timing` から、端の量子ビットの保持時間を読む |
| `src/plot_timing.py` | 保持時間と忠実度の図 |
| `src/plot_article_figs.py` | 記事に載せた図（結果、スワッピングの手順、チップ上の一本道、待ち時間）。`figs/` に出力 |
| `src/crosstalk.py` | 追加実験: 隣の量子ビットの読み出しの影響 |
| `src/dd.py` | 追加実験: ダイナミカルデカップリング |
| `data/` | 実機とシミュレーションの生データ（ショットごとのビット列）、実行条件、解析結果 |

## 実機ジョブ（2026-12-01、ibm_kingston）

| ジョブ | job_id |
|---|---|
| パイロット | dc7691eq4uuc73acllhg |
| 本番 | dc76b2ts2omc738j2leg |
| 隣の読み出しの影響 | dc76r8uq4uuc73acmr90 |
| ダイナミカルデカップリング | dc76v0inj2vs73dntv70 |

値はすべて読み出し誤りを補正していない生の値です。誤差は統計誤差のみです。

パイロットのジョブに含まれる wait の点（F = 0.311）は、鎖の全量子ビットを待たせていた修正前の回路で取ったものです。現在の `src/swapchain.py` は、両端だけを待たせる回路になっています。

## License

MIT
