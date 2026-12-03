# シミュレーション用の衝突形状

リンクの衝突形状は、シミュレータの中でそのリンクがどう物に触れるかを決めます。
sw2robot は既定でリンクの CAD メッシュを使い、MuJoCo などのシミュレータはメッシュを
凸包にして扱います。箱なら問題ありませんが、物を引っ掛けたり受け止めたりするための凹んだ形
（フックの内側、溝、受け皿）は埋まってしまいます。このページでは、棒にぶら下がる
ロボットでこれを直し、MuJoCo で確かめ、最後に強化学習で棒のまわりを回らせます。

<video controls muted loop playsinline width="100%" src="../../images/collision_editor_demo.mp4"></video>

| | |
| --- | --- |
| 例 | [`examples/hook_robot`](https://github.com/jsk-ros-pkg/solidworks_urdf_exporter2/tree/main/examples/hook_robot): 箱形の胴体、フック（直径 8 mm の丸断面を 240° の円弧に曲げた形）、回転関節の腕 2 本 |
| 必要なもの | sw2robot。3 節は `mujoco`、4 節は NVIDIA GPU と JAX・MuJoCo MJX・Brax |

## 1. CAD メッシュでは足りない理由

フックの凸包は円弧の開いた部分をふさいでしまいます。円弧の中心（フックの内面から 21 mm）
が中身の詰まった形状の内側に入るので、シミュレータの中では棒を掛ける場所がなくなります。

MuJoCo はどのメッシュも凸包として衝突計算するので、メッシュを細かくしても解決しません。
CoACD で凸分解すれば円弧は開いたままですが、多数のメッシュに分かれます。
フックのような形なら、形に沿って少数のプリミティブを並べるほうが手軽です。

## 2. エディタで衝突プリミティブを作る

パッケージを開いてフックを選びます。

```bash
python -m sw2robot.exporter.build examples/hook_robot \
    --config examples/hook_robot/hook_robot.joints.yaml
sw2robot-web examples/hook_robot
```

リンクパネルの **衝突形状** セクションで、選んだリンクの衝突形状を編集します。

- **元形状**: 衝突形状のもとになるもの。**CADメッシュ**（既定）、**凸包**、
  **CoACD 凸分解**（しきい値と最大パーツ数を指定）、**メッシュファイル**
  （部品の座標系で作った自分のメッシュ）、**なし**。
- **プリミティブ**: 直方体・円柱・球・カプセル。**元形状を置換** するか
  **元形状に追加** するかを選びます。
- **フィット**: リンクのメッシュにプリミティブを当てはめ、一覧に追加します。
  **球** はメッシュが囲む中身を覆います（凸包ではなくメッシュそのものなので、
  円弧の内側は開いたままです）。**最大誤差**（球が部品からはみ出してよい距離）か
  **個数** で指定します。**カプセル列** はフックや棒、取っ手のような線状の部品に沿って
  **セグメント数** 個、または最大誤差を満たすだけの数のカプセルを並べます。
  **範囲を指定** すると、クリックした点から半径 r 以内の部分だけをフィットします。
- プリミティブをクリックすると手で調整できます。3D ビューのギズモ（**移動**・
  **回転**・**サイズ変更**）と、mm と度の数値欄です。**配列** で直線に沿って、
  または軸まわりにコピーできます。

変更は 1 回ずつ取り消せます。変更するたびに関節設定へ保存され、URDF も作り直されます。

フィットの方法ごとの比較です（どの方法でもフックの表面はすべて覆われています）。

| フィット | 個数 | フックの表面からのはみ出し（最大） | 円弧の中心から最も近い形状までの距離 |
| --- | ---: | ---: | ---: |
| CAD メッシュそのもの | | | 21.0 mm |
| 凸包 | 1 | | 0（埋まる） |
| 球、最大誤差 4 mm | 33 | 5.9 mm | 15.9 mm |
| 球、最大誤差 2 mm | 75 | 4.0 mm | 17.9 mm |
| 球、最大誤差 1 mm | 276 | 3.1 mm | 18.5 mm |
| 球、個数 12 | 12 | 19.4 mm | 3.9 mm |
| カプセル列、6 セグメント | 6 | 8.0 mm | 13.0 mm |
| カプセル列、12 セグメント | 12 | 3.7 mm | 18.3 mm |

カプセル 12 個は球 75 個と同じくらい形に沿っていて、衝突計算の対象は 6 分の 1 で済みます。
この例ではカプセル 12 個を使っています。フィットは Python からも呼び出せます。
上の表の数値は、次のコードで測ったものです。

```python
import xml.etree.ElementTree as ET

from sw2robot.exporter import collision_fit as F

pkg = "examples/hook_robot"
urdf = ET.parse(f"{pkg}/urdf/hook_robot.urdf").getroot()
mesh = F.link_mesh(urdf, pkg, "hook_1")        # リンク座標系、メートル
for prims in (F.fit_spheres(mesh, max_error=0.002),
              F.fit_capsule_chain(mesh, segments=12)):
    report = F.fit_report(mesh, prims)         # uncovered / overreach / count
    gap = F.union_signed_distance(prims, [[0.0, 0.0, 0.0]])[0]  # 円弧の中心
    print(report, f"gap {gap * 1e3:.1f} mm")
```

結果は `hook_robot.joints.yaml` の `collision:` に保存されます。手で書くこともできます。

```yaml
collision:
  hook_1:
    combine: replace          # プリミティブで元形状を置き換える
    primitives:
    - name: fit_capsule_0
      type: capsule
      xyz: [0.02563, 0.0, 0.04971]          # リンク座標系、m
      rpy: [-3.04765, 0.0, 1.5708]
      radius: 0.00648
      length: 0.01301         # 両端の球の中心間の距離
    - name: fit_capsule_1
      ...
```

ほかのキー（`mode: hull | coacd | file | none`、`coacd:` の設定、`file:`）は
README の *Collision geometry per link* にあります。

## 3. MuJoCo で確かめる

エディタの **Export** 欄の **⬇ MuJoCo (MJCF)** か、コマンドで書き出します。

```bash
python -m sw2robot.exporter.build examples/hook_robot \
    --config examples/hook_robot/hook_robot.joints.yaml --mujoco
```

URDF にはカプセルの形状がないため、URDF では各カプセルを円柱 1 つと球 2 つで表します。
MuJoCo へ書き出すと、それぞれが MuJoCo の `capsule` ジオム 1 つに戻ります
（`hook_robot_mjcf/mjcf/hook_robot.xml` に 12 個）。

ロボットを吊るすには棒が必要です。`examples/hook_robot/rl/build_scene.py` は、例を
sw2robot でビルドして MJCF を書き出し、水平な棒（半径 5 mm のカプセル）を置き、
時間刻みを 1 ms にして、下の接触設定を加えます。静止してぶら下がったときの姿勢も
求めて `hang.json` に保存します。

```bash
cd examples/hook_robot/rl
python build_scene.py --arm-length 1 --arm-mass 1   # CAD どおりのロボット
```

!!! warning "接触の硬さ"
    MuJoCo の既定の接触時定数（`solref="0.02 1"`）は、細い棒に掛かったフックには
    柔らかすぎます。20 rad/s で回転させると、0.04 秒で棒がフック（太さ 8 mm）に 10 mm
    めり込み、フックが外れます。`solref="0.004 1"`（`build_scene.py` が全ジオムに
    設定する値）なら、めり込みは 0.7 mm 未満です。これで棒がフックをすり抜けることは
    なくなります。ただし、これだけで回転するロボットが棒から外れなくなるわけでは
    ありません。
    時間刻みは時定数より十分小さくします（ここでは 1 ms）。

CPU 版の MuJoCo で簡単に確かめます。ぶら下がった姿勢でロボットを棒に掛け、5 秒間シミュレーションします。

```python
import json
import math

import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path("models/scene_cpu.xml")
d = mujoco.MjData(m)
h = json.load(open("models/hang.json"))
a = h["pitch0"]                      # 棒（ワールド Y 軸）まわりの傾き
rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0],
                [-math.sin(a), 0, math.cos(a)]])
d.qpos[:3] = [0, 0, h["bar_height"]] - rot @ h["bar_point_base"]
d.qpos[3:7] = [math.cos(a / 2), 0, math.sin(a / 2), 0]
base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
while d.time < 5.0:
    mujoco.mj_step(m, d)
centre = d.xpos[base] + d.xmat[base].reshape(3, 3) @ h["arc_centre"]
print(f"arc centre {1e3 * math.hypot(centre[0], centre[2] - h['bar_height']):.1f}"
      " mm from the bar")     # 約 14 mm: 棒がフックの内側に掛かっている
```

カプセルの代わりに凸包を使うと、円弧の中心が衝突形状の内側に入るので、そもそも棒を
フックに掛けられません。

## 4. 応用: 強化学習で振り上げる

![MuJoCo で棒のまわりを回るフックロボット](images/hook_swing_up.gif){ width="320" }

[`examples/hook_robot/rl`](https://github.com/jsk-ros-pkg/solidworks_urdf_exporter2/tree/main/examples/hook_robot/rl)
は、静止した状態から腕を動かして胴体を棒の上まで振り上げ、外れずに回り続ける方策を
学習します。MuJoCo MJX と Brax の PPO を使い、GPU 上で 4096 個の環境を並列に動かします。

| | |
| --- | --- |
| モデル | 3 節のシーン。MJX 用では胴体と腕の衝突メッシュを直方体に置き換え（CAD でも直方体の形）、フックのカプセル 12 個はそのまま使う |
| 腕 | CAD の 2 倍の長さ・4 倍の重さ。サーボのゲインもそれに合わせて大きくする。目標角の変化は最大 8 rad/s |
| 方策 | 20 ms ごとに腕の目標角を出力。入力は胴体の角度と角速度、棒に対するフックの位置、腕の状態、エネルギー |
| 学習 | 3 段階で、各段階は前の段階の結果から学習を続ける。RTX 4080 クラスの GPU 1 枚で約 12 分・45 分・24 分（計約 80 分） |

腕を大きくしているのは、CAD どおりの腕（15 g、100 mm）を 8 rad/s に制限したサーボで
動かしても、156 g の胴体とフックを棒の上まで振り上げるだけのエネルギーを溜められない
からです。`build_scene.py --arm-length 2 --arm-mass 4`（既定値）が、シミュレーション用の
モデルで腕のメッシュと慣性を引き伸ばします。CAD そのものは変えません。

インストール（CUDA 12 が使える Linux。Brax 0.14.2 は 0.10 より前の JAX でしか動きません）:

```bash
cd examples/hook_robot/rl
pip install -r requirements.txt     # jax[cuda12]==0.9.2, brax==0.14.2, mujoco, mujoco-mjx
python build_scene.py               # models/: scene_cpu.xml, scene_mjx.xml, hang.json
```

学習:

```bash
python train.py --out runs/stage1 --steps 30_000_000
python train.py --out runs/stage2 --steps 150_000_000 \
    --restore runs/stage1/params.pkl
python train.py --out runs/stage3 --steps 60_000_000 --episode-s 20 \
    --prog-cap 12 --e-clip 1.2 --restore runs/stage2/params.pkl
```

報酬は次の 3 つです。ぶら下がった姿勢から最も大きく回った角度が更新された分、
半回転を新たに達成するごとのボーナス、胴体の力学的エネルギーです。フックが棒から
外れると罰を与えます。エピソードの 4 分の 1 は、ランダムに揺れたり回ったりしている
状態から始めるので、棒の上を越えたあとの動きも学習できます。3 段階目ではエピソードを
20 秒にし、報酬の対象になる回転速度に 12 rad/s の上限を設けます（それより速く回っても
回転の報酬は増えません）。

静止状態から、MJX と CPU 版の MuJoCo（胴体と腕の衝突形状は CAD のメッシュ）で評価し、
CPU 版の結果を描画します。

```bash
python evaluate.py runs/stage3
MUJOCO_GL=egl python render.py runs/stage3     # runs/stage3/policy.gif
```

上のアニメーションの方策を静止状態から 20 秒動かした結果:

| | MJX | CPU MuJoCo |
| --- | ---: | ---: |
| 初めて棒の上を越える | 2.36 秒 | 2.32 秒 |
| 20 秒間の回転数 | 72 | 71 |
| フックが棒に留まる | はい | はい |
| 腕の速度、最大（99 パーセンタイル） | 8.3（6.4）rad/s | 11.8（10.2）rad/s |
| サーボのトルク、最大（99 パーセンタイル） | 0.90（0.62）N m | 1.97（1.45）N m |

腕の *目標角* は 8 rad/s より速く変化しませんが、腕そのものは目標角を追いかける途中で
それより速く動くことがあります。MJX より CPU 版の MuJoCo のほうがこの差が大きく出るので、
実際のサーボの性能と比べるときは CPU 版の数値を見てください。
