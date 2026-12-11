# コピーから変換する: sw2robot-pack

アセンブリは、部品の場所を絶対パスで記録しています。フォルダをそのままコピーしても、
コピーは元のファイルを指したままなので、開くと元のファイルを読み、保存すると元のファイルに
書き込むおそれがあります。`sw2robot-pack` は、自分自身だけを指すコピーを作ります。
次のようなときに使います。

- 共有ドライブや同期ドライブ（Google ドライブ、サーバ）にあるロボットを、そこのファイルに
  触れずに変換したいとき
- 元のフォルダがない別の PC にロボットを渡したいとき
- ネットワーク越しだと開くのが遅いアセンブリを手元にコピーしておき、次からの変換を
  ローカルのファイルで始めたいとき

| | |
| --- | --- |
| 必要なもの | Windows、SolidWorks、`pip install sw2robot` |
| 読むもの | アセンブリと、それが参照するすべてのファイル（書き込みはしません） |
| 書くもの | 新しい空のフォルダ 1 つ |

## 1. アセンブリをまとめる

```powershell
sw2robot-pack "G:\Shared drives\Designs\robot\robot.SLDASM" -o C:\work\robot --allow-missing
```

Google ドライブ上の 56 ファイルの 4 脚ロボットで、18 秒かかりました。

```text
[pack] robot.SLDASM: 56 references
[pack] 2 of them are kept inside their parent assembly (imported or virtual) and travel with it
[pack] missing (left as stored): G:\マイドライブ\Dropbox\designs\common\circuit\A603_pcba.SLDASM
[pack] missing (left as stored): G:\マイドライブ\Dropbox\designs\common\circuit\MCADID0005216_3D-simplified.SLDPRT
[pack] copying 53 file(s)
[pack] 56 reference(s): all inside C:\work\robot, except the 2 missing
[pack] opened the copy: 144 component(s) load from the folder (18 suppressed, 20 inside their parent, 2 missing as in the source, 0 lightweight)
[pack] done: C:\work\robot\robot.SLDASM
```

あとは、いつもどおりコピーから変換します。

```powershell
sw2urdf C:\work\robot\robot.SLDASM -o out -n robot
```

このコマンドは自分で SolidWorks を起動するか、`$SOLIDWORKS_PID` が指す SolidWorks を
使います。その SolidWorks では、ドキュメントを 1 つも開いていない状態にしてください。
コピーにはドキュメントが閉じている必要がありますが、閉じると保存していない変更が
失われるので、`sw2robot-pack` は勝手に閉じずに止まります。

## 2. 何をしているか

1. アセンブリが参照するすべてのファイルを、下の階層まで SolidWorks に問い合わせます。
   さらにアセンブリを読み取り専用で開き、各コンポーネントがどこから読み込まれるかを読んでから、
   保存せずに閉じます。この PC にないドライブに記録された参照は、参照の一覧に出てこないためです
   （部品メーカーからダウンロードしたアセンブリは、メーカー側の `p:\temp\...` のパスを
   記録していることがよくあります）。SolidWorks はその部品をアセンブリと同じフォルダから読み込みます。
2. いちばん上のアセンブリに `CopyDocument` を 1 回だけ呼び、すべての古いパスと新しいパスを
   渡します。SolidWorks はすべてのファイルを書き出し、どの階層の参照も一度に書き換えます。
   そのあと、予定したファイルがすべて書かれたことを確かめます。
3. （アセンブリごとにコピーすると、上の階層の数だけ同じサブツリーをコピーし直します。
   下の 4 脚ロボットで 9 秒に対して約 90 秒、272 ファイルの脚では 2 時間を超えました。）
4. コピーの参照を読み直し、すべてがフォルダから読み込まれることを確かめます。判定は
   SolidWorks と同じで、記録されたパスがあればそこ、なければ参照している側のドキュメントの
   フォルダです。部品自身の外部参照（派生部品や挿入部品）はコンポーネントではなく、この PC に
   ないパスで記録された参照はコピー前の一覧に出てきません。コピーがそうしたファイルを参照していて、
   別の書き方のパス（`共有ドライブ` / `Shared drives`、別名）にファイルがあれば、それも
   フォルダにコピーし、新しいものが出なくなるまで繰り返します。それを参照しているコピーは
   `ReplaceReferencedDocument` でそのコピーを指すように書き換えます（書き換わらなければ
   止まります）。最後に、コピーに記録されたどのパスも、どの書き方（別の言語のドライブの
   フォルダ名、別名、使われている別のドライブ文字）でもフォルダの外のファイルを指して
   いないことを確かめます。この PC にないパスでも、ほかの PC にはあって、そちらでは元の
   ファイルを先に開いてしまうためです。取り込み・書き換え・確認の対象は、参照元を開くときに
   SolidWorks が読み込む参照だけです。アセンブリの部品とサブアセンブリ、部品の親部品（ベース、
   派生、ミラー）がこれに当たります。部品からアセンブリへのインコンテキスト参照と、取り込み元
   （`.par`、`.step` など）は開くときに読み込まれません。これらは元の場所を指したまま、
   `external_unloaded` と 1 行の進捗表示に挙げます。Toolbox の部品
   （`SOLIDWORKS Data <年>\browser\`）はライブラリのままにします。
5. コピーを開き、すべてのコンポーネントがフォルダから読み込まれることを確かめます。
   このあいだ、*参照ドキュメント* の検索フォルダ（ツール > オプション >
   ファイルの検索）を空にし、終わったら元に戻します。SolidWorks はコピー自身の
   フォルダより先にそこを探すので、元のプロジェクトのフォルダが登録されていると
   元のファイルを読んでしまい、確認の意味がなくなるためです。
   コピーは `OpenDoc7` で *表示のみ* をオフにして開きます。大規模設計レビューのしきい値を
   超えると、SolidWorks は表示のみで開いてしまい、コンポーネントを確かめられないためです。
   軽量化されたコンポーネントは先に解決します。軽量のまま残っても、ファイルがフォルダに
   あれば読み込めたものとして数えます。Toolbox の部品（`SOLIDWORKS Data\browser\` の下）は
   止めずに表示だけします。各 PC の Toolbox ライブラリから読み込まれるためです。
   `--no-check` でこの手順を省けます。

親のアセンブリの中に入っているコンポーネント（アセンブリに読み込んだ STEP、仮想部品）は
コピー不要です。記録されたパスは一時フォルダ（`...\Temp\swx<番号>\IC~~\` や `VC~~`）を
指していて、SolidWorks は親を開くたびに親の中身からそこへ書き出します。そのため、
そのパスはほかの PC には存在しません。`sw2robot-pack` はその数を表示し、親の中に残します。

すべてを **平らな 1 つのフォルダ** に入れます。SolidWorks は参照を、まず記録された
パスで探し、次に参照している側のドキュメントと同じフォルダで探します。平らなフォルダなら、
移動しても zip で渡しても開けます。

## 3. 止まるとき

`sw2robot-pack` は、そろっているように見えるだけのコピーを作らず、止まります。

| メッセージ | 原因 | 対処 |
| --- | --- | --- |
| `is not empty` | 出力先のフォルダにファイルがある | 新しいフォルダを指定する |
| `document(s) are open in this SolidWorks` | 使う SolidWorks でドキュメントが開いている | 閉じるか、SolidWorks を自分で起動させる |
| `reference(s) are not on this PC` | 記録されたパスにも別名の場所にもないファイルを参照している | ファイルを探すか、`--alias OLD=NEW` か `--allow-missing`（どちらも下記）を指定する |
| `different files share a name` | 開いたアセンブリが、名前が同じで中身の違うファイルを 2 つとも読み込んでいる。SolidWorks では起きないはずのこと（下の「名前が同じファイル」） | 先に SolidWorks でどちらかの名前を変え、報告する |
| `CopyDocument did not write` | SolidWorks がコピーの一部のファイルを書かなかった | できればアセンブリを添えて報告する |
| `opened view-only (Large Design Review)` | コピーを編集できる状態で開けなかった | SolidWorks のバージョンを添えて報告する |
| `still references ... outside` / `did not load from` | コピーが元のファイルを指したままになった | できればアセンブリを添えて報告する |

### 名前が同じファイル

名前が同じでも中身まで同じなら問題ありません。フォルダには 1 つだけコピーします。

別々のフォルダにある、名前が同じで中身の違うファイルは、平らなフォルダに両方は入りません。
SolidWorks にも同じ制約があります。開いておけるドキュメントはファイル名ごとに 1 つなので、
アセンブリが両方を参照していても、その名前のコンポーネントはすべて片方から読み込まれます。
`sw2robot-pack` は、元のアセンブリが実際に読み込んでいるその 1 つをコピーします。
どれかは、元のアセンブリを開いているあいだに SolidWorks がその名前で開いているドキュメントで
見分けます。コンポーネントは参照しているファイルを返すので、同じ名前の 2 つのコンポーネントが
別々のファイルを返すことがあるためです。
もう片方のパスもすべてそのコピーに対応させるので、そちらを参照しているドキュメントも
フォルダの中を指すように書き換わります。両方のパスを 1 つのコピー先に対応させると、
`CopyDocument` は先に出会ったほうを書きます（あるロボットの部品 4 つのうち 2 つで、残さなかった
ほうのファイルを書きました）。そこでコピーのあと、残した部品が残さなかったほうとバイト単位で
同じなら、残したほうで上書きします。残したアセンブリの参照が残さなかったほうの参照と一致する
ときは、残したほうのファイルからそのアセンブリだけをコピーし直し、それでも一致しなければ
止まります。まとめたロボットは、設計者が SolidWorks で見ているものと同じになります。
もう片方はコピーせず、表示します。

```text
[pack] warning: G:\...\tail\unit\U.SLDASM is stood in for by G:\...\body\unit\U.SLDASM (the open source loads that one for every component of the name)
```

結果の `stood_in` に一覧が入ります。代わりにされたアセンブリだけが参照するファイルは
`below_stood_in` に入り、それでもコピーします。残したアセンブリが、参照の一覧に出てこない
パスで同じ名前のファイルを参照していることがあり、SolidWorks はそれをフォルダの中から
名前で見つけるためです。どちらのファイルも読み込むコンポーネントがない
（たとえば抑制されたコンポーネントの下にしかない）ときは、どれを残しても同じです。
パスの順で先のものを選び、`CopyDocument` が別のものを書いたときはそちらを残します。
警告には残したファイルを書きます。開いているドキュメントからどれを読み込んでいるか分からず、コンポーネントが
複数のファイルを参照しているときは、`different files share a name` で止まります。

### アセンブリと同じフォルダにある参照

SolidWorks は参照を、まず記録されたパスで探し、次に参照している側のドキュメントと
同じフォルダで探します。`sw2robot-pack` も同じ順に探します。記録されたパスにない参照は、
参照しているアセンブリと同じフォルダからコピーし、表示します。コピーの対応表には、
記録されたパスに加えて、いまある場所のパスも入れます。参照している側が別のドライブ文字や
別の言語のドライブのフォルダ名で記録していることがあるためです。それでも `CopyDocument` が
書かなかったアセンブリは、そのアセンブリだけに `CopyDocument` を呼んでコピーし、参照を
書き換えます。バイト単位のコピーでは元のファイルへのパスが残ってしまうためです。

```text
[pack] 1 reference(s) are not at their stored path but beside the document that references them, where SolidWorks looks next: [...]
```

### 別のパスで記録された参照

参照は、アセンブリを保存したときのパスで記録されています。ファイルがいまは別の場所に
あるときは、古い先頭部分と新しい先頭部分を指定します。

```powershell
sw2robot-pack D:\robot\robot.SLDASM -o C:\work\robot --alias "D:\old_server\=E:\cad\"
```

別名は両方向に試します。Google ドライブ（パソコン版）には指定不要です。最上位のフォルダ名は
使う人の言語で変わります（`Shared drives` / `共有ドライブ`、`My Drive` / `マイドライブ`）。
`sw2robot-pack` は両方の名前を自分で試します。

### どこにもない参照

アセンブリには、作った人の PC にしかなかったファイルへの参照がよく残っています。
STEP を読み込んだときに残る、ほかの人の一時フォルダの部品
（`C:\Users\<名前>\AppData\Local\Temp\swx...`）や、その後に移動したフォルダなどです。
これらは元のアセンブリからも読み込めません。`--allow-missing` を付けると、それ以外を
すべてコピーし、読み込めないものを一覧にします。

```text
[pack] missing (left as stored): C:\Users\someone\AppData\Local\Temp\swx8964\IC~~\camera.stp.SLDASM
```

コピーは、元のアセンブリと同じだけそろった状態で開きます。コピーがフォルダの外を
参照してよいのは一覧にあるパスだけで、それ以外があれば今までどおり止まります。

## 4. 一緒にコピーされないもの

- **外観の画像。** 外観は画像を絶対パスで記録しているので、別の PC ではテクスチャが
  付かず単色で開きます。形状・質量・合致には影響しません。
- **アセンブリが参照していないファイル**：図面、メモ、STEP 出力など。

## 5. Python から使う

```python
from sw2robot.exporter.pack import pack
from sw2robot.exporter.swcom import SolidWorks

with SolidWorks() as sw:
    report = pack(sw.app, r"G:\Shared drives\Designs\robot\robot.SLDASM",
                  r"C:\work\robot")
print(report["document"], report["components"])
```

`pack` は、コマンドと同じメッセージの `PackError` を送出します。
