# Opt v4 → Opt v5

[日本語](#日本語) · [Opt v4 distribution and restore point](https://github.com/15yen/xolotl-ds41-rtx5090-opt/tree/51439a953c141ff2cd007240d47167571cf9b4f1)

Use this kit once on the seven Opt v4 patches **and** the v4 cumulative llama.cpp patch. The v4 distribution commit is `51439a953c141ff2cd007240d47167571cf9b4f1`. Keep your existing model files, blobs, routing data and settings. The kit includes the updated build script. Run the commands from the extracted directory containing `configs` and `upgrades`. Set `X` to the engine checkout. Stop your test engine before rebuilding.

```bash
X=/path/to/Xolotl
U="$PWD/upgrades/v4-to-v5"
git -C "$X" status --short
git -C "$X/third_party/llama.cpp" status --short
"$U/upgrade.sh" --check "$X" &&
  "$U/upgrade.sh" "$X" &&
  ./configs/build-rtx5090.sh "$X"
```

Review local changes in both trees. Save independent copies of personal edits before proceeding. The expected uncommitted v4 llama.cpp changes, including its seven new files, must remain in place. The script checks both patch digests, both source trees and both applications before making changes. It reads tracked files and the known new files through a temporary index. Both scripts load `configs/cuda-sources.bash` from the kit. They also reject unexpected CUDA files matched by the ggml or EXL3 CMake globs, even if ignored by Git. Move reported files outside those paths before retrying. Unrelated untracked files stay in place. A differing source tree stops the update. Keep other writers out of both trees during application.

Changes stay in the working trees. HEAD and the real indices stay in place. Include the two new headers if recording the changes in your own branch. Do not use the fresh-install series on top of v4. After a build failure, fix the build and rerun only the build command or roll back both sources.

## Return to v4

```bash
"$U/upgrade.sh" --reverse --check "$X" &&
  "$U/upgrade.sh" --reverse "$X" &&
  ./configs/build-rtx5090.sh "$X"
```

This reverses only the two increments. It also works on an unmodified fresh Opt v5 installation, where HEAD still contains the nine commits. To retain separate clean version histories, use a separate checkout of the linked v4 distribution. Restore from the pinned upstream commits below with its seven patches and its own cumulative llama.cpp patch.

## Interrupted updates

On a normal application error the script tries to undo each completed step, in reverse order. After an interruption inspect both trees and run the appropriate `--check` again. If one side alone was upgraded, undo just that side using **one** of the following command pairs. Use the forward form without `-R` to undo an interrupted downgrade. If a check fails, preserve the working files and reconcile them with a separate copy. Rebuild only after both versions match.

```bash
# Only Xolotl was upgraded
git -C "$X" apply -R --check "$U/xolotl.patch" &&
  git -C "$X" apply -R "$U/xolotl.patch"
```

```bash
# Only llama.cpp was upgraded
git -C "$X/third_party/llama.cpp" apply -R --check "$U/llama.cpp.patch" &&
  git -C "$X/third_party/llama.cpp" apply -R "$U/llama.cpp.patch"
```

## 日本語

公開 v4 の本体7件と v4 版 llama.cpp 累積差分を適用済みの環境専用です。先頭の手順で `X` を実際の Xolotl に設定し、展開先の `configs` と `upgrades` が並ぶ階層から実行します。ビルド前に対象エンジンを停止してください。モデル、Blob、設定、ルーティング用データはそのまま使えます。更新 ZIP に含まれるビルドスクリプトを使ってください。

両方の作業状態を確認し、独自の編集は別に保管します。llama.cpp は v4 適用分が未コミットのままで構いません。新規7ファイルも残します。スクリプトは SHA-256 と両ソースのツリー、両方の適用可否を先に検査します。実際のインデックスや HEAD を動かさず、作業ファイルだけを更新します。ビルドと更新の両方で同梱の `configs/cuda-sources.bash` を読み込み、ggml と EXL3 の CMake が拾う余分な CUDA ファイルは Git の無視対象でも検出します。表示されたパスのファイルは対象外へ移動して再実行してください。無関係な未追跡ファイルは残ります。同時編集は避けてください。変更を自分でコミットする場合は本体の新規ヘッダー2件も含めます。

切戻しは「Return to v4」の3コマンドで両側の増分だけを撤回し、再ビルドします。新規導入した v5 でも使えますが、その場合は HEAD に9コミットが残ります。履歴も分離するには、上記リンクの v4 配布コミットを別に取得し、下表の上流基点へ旧7件と旧累積差分を適用します。

適用中にエラーが起きると完了した差分を逆順で戻します。中断後は両側を点検し、片側だけ更新済みなら「Interrupted updates」の該当する組だけを実行します。撤回中に片側だけ戻った場合、その側を v5 に戻すには `-R` を外します。検査に失敗したときは作業内容を保全し、別コピーと照合してください。ビルドだけが失敗したときは再適用せず、ビルドの再実行か両側の切戻しを行います。

| Source | Upstream commit | Opt v4 tree | Opt v5 tree |
|---|---|---|---|
| Xolotl | `ae7d6c8555740510bd9658f436b96a2f02291b80` | `b1a9c172c600ffcbd5d486951f372984d5ab7158` | `398a0f5145519d0b84f201195b19dfce01273887` |
| llama.cpp | `6050b467c07a95c7b87debd4ddac2f8ba8d9b807` | `d4f6424453e75c49e092fabe50e7c0c2bf9a9b39` | `17ab8b578983355c3ad2364648a77fafc7dd2004` |
