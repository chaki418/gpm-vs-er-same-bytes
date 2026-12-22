# 継続学習の「復習」と「勾配射影」を、同じバイト数で比べた実験

古いデータを残して復習する方法（ER）と、残さずに勾配を射影する方法（GPM）を、使う記憶の量をバイトでそろえて比べた実験のコードと結果です。SF小説『シンギュラリティ・イヴ』の主人公が作中で書いた論文も、同じ条件で実装して並べています（「薫の方法」）。

実装・実験・この説明は、AI（Claude）が担当しました。

## 結果（10課題を順に学んだ後の、全課題の平均の正答率。5回の平均）

| データ | 記憶の量 | 勾配射影（GPM） | 復習（ER） |
|---|---|---|---|
| CIFAR-100 | 約1,180KB | 66.74% | 55.50%（375枚） |
| 並べ替えMNIST | 約1,780KB | 93.23% | 92.58%（2,260枚） |
| 並べ替えMNIST | 約450KB（行列を1バイトに丸めて、使う時に直角に直す） | 93.59% | 89.58%（580枚） |

小さなモデルと短い学習の結果です。大きなモデルで同じになるかは分かりません。

## 中身

| 場所 | 中身 |
|---|---|
| `実験/mnist.py`、`実験/写真.py` | 方法の実装（並べ替えMNIST、CIFAR-100） |
| `実験/実行.py`、`実験/実行_写真.py` | 調整と本番の実行 |
| `実験/追加_直角.py`、`実験/追加_直角2.py` | 丸めた行列を直角に直す確かめ（結果を見た後に足した物） |
| `実験/予測.md`、`実験/予測_写真.md` | 結果を見る前に書いた条件と予測 |
| `実験/結果/` | 全部の結果。`t_` と `ct_` が検証用データでの調整、`f_` と `cf_` が試験用データでの本番 |
| `実験/集計.py`、`実験/作図.py` | 平均の表と、図2枚を作る |

## 結果だけ見る（データもGPUも要りません）

```
pip install -r requirements.txt
cd 実験
python 集計.py f_gpm f_er f_kaoru
python 作図.py 数字
python 作図.py 写真
```

図は Noto Sans JP の字体を使います。入っていないと、日本語が四角になります。

## 実験をやり直す

1. [データ/README.md](データ/README.md) のとおりに、データを置く。
2. `実験` フォルダで `python 確かめ.py` を動かす。
3. 調整 → 本番の順に動かす。本番は、調整の結果から設定を自動で選びます。

```
python 実行.py t_gpm t_er t_er2 t_er3 t_kaoru t_kaoru2 t_kaoru3 t_kaoru4 t_kaoru5 t_base t_base2 t_k0 t_k0b t_opt t_opt2 t_opt3
python 実行.py f_gpm f_er f_kaoru f_k0 f_base f_opt_m f_opt_a
python 追加_直角.py
python 追加_直角2.py
python 実行_写真.py ct_gpm ct_gpm2 ct_base
FM=95,375,1000,3000 python 実行_写真.py ct_er ct_er2 ct_kaoru
python 実行_写真.py cf_gpm cf_base cf_er cf_kaoru
```

- `結果` に同じ名前のファイルがあると、MNISTは上書きし、CIFAR-100は続きから足します。最初からやり直す時は、`結果` を別の場所へ移してください。
- RTX 4070（12GB）、Python 3.12、PyTorch 2.6.0 で動かしました。全部で数時間かかります。
- 乱数は固定していますが、GPUの計算では、同じ設定でも正答率が少し変わる事があります。

## もとにした研究

- [Gradient Projection Memory](https://arxiv.org/abs/2103.09762)（ICLR 2021）。公式コードの手順を読んで書き直した物で、公式コードそのものではありません。
- [FS-DGPM](https://arxiv.org/abs/2110.04593)（NeurIPS 2021）、[SGP](https://arxiv.org/abs/2302.01386)、[A Model or 603 Exemplars](https://arxiv.org/abs/2205.13218)
