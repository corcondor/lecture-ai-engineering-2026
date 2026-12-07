# 第7回 解答

## 演習

<!-- アカウント ID・メールアドレス・トークン・パスワード・画面の URL は書かないでください。`aws sts get-caller-identity` の `Arn` にはメールアドレスが含まれるので貼りません。plan は、problem.md の STEP 3 の手順 5 のコマンド（`terraform show -no-color day7.tfplan | sed ...`）の結果から貼ります。終わらなかった STEP は、空欄のままでかまいません。 -->

- STEP 3 の plan の最後の行：`Plan: 36 to add, 0 to change, 0 to destroy.`
- STEP 3 の plan のうち、`aws_lambda_function.chat` のブロック（`# aws_lambda_function.chat will be created` の行から、対応する `}` まで）：

```text

```

- STEP 4 の apply の最後の行：`Apply complete! Resources: 36 added, 0 changed, 0 destroyed.`
- STEP 4 の `cloudfront_distribution_id`：`ELEXAT8IE6D3`
- STEP 5 のログイン前の API の結果（`curl` の 1 行目に相当するステータス）：`HTTP 401`。CloudFront の画面自体は `HTTP 200`。
- STEP 5 の Lambda のログ（STEP 5 の手順 7 のコマンドで表示された行）：

```text

```

- 気づき・疑問：

## 宿題

<!-- 基礎・実装・発展1・発展2の順に進め、できたところまで書いて提出します。 -->

- どこまで進んだか：講座 AWS にデプロイし、「実装」の設定変更・再デプロイ・同一質問での比較・切り戻しまで実機で確認。受講者本人がブラウザでアプリにログインし、質問への応答を確認した。
- やったこと：講座で割り当てられた AWS アカウントの `us-east-1` に Terraform でデプロイした。設定モデルは `us.amazon.nova-lite-v1:0`。講座アカウントからの Bedrock 直接呼び出しは日次トークン上限の `ThrottlingException`。これはチャットアプリ経由の結果ではなく、デプロイ済みの Lambda を使った共有 Bedrock 側の結果は下記。
- 基礎の記録：画面は公開されるが、チャットは招待済みユーザーが Cognito にログインした場合に限られ、自己登録はない。画面は S3 + CloudFront、チャット API は JWT を検証する API Gateway と Lambda、推論は Bedrock、実行ログは CloudWatch Logs。Terraform の state は別の非公開 S3 バケット。月2万リクエスト、各入力500・出力200トークンと仮定すると Nova Lite の推論費は `10 × 0.06 + 4 × 0.24 = 1.56 USD/月`（[AWS の料金例](https://aws.amazon.com/tw/blogs/machine-learning/effective-cost-optimization-strategies-for-amazon-bedrock/)、付帯費用を除く仮定値。アプリの実測値ではない）。
- AI ツールを使った箇所と、自分で確かめた範囲：本人が講座 AWS の認証を行った。コマンド操作、AWS の出力・HTTP ステータスの確認、記録の下書きは AI が支援した。アプリへのログインと質問への応答は、受講者本人がブラウザで別途確認した。
- 気づき・疑問：

### 実装 の記録

<!-- 実装まで進んだら書きます。 -->

- 変更したところと理由：`simplechat/lambda/index.py` の Bedrock `inferenceConfig.maxTokens` を 512 から 16 に変更した。短い上限が回答の完結性と出力トークン数に与える影響を、モデル・入力・会話履歴を固定して確認するため。
- plan の差分：変更前の `terraform plan` は差分なし。変更時は `Plan: 0 to add, 1 to change, 0 to destroy.`。`aws_lambda_function.chat` の `source_code_hash` だけが設定上変わる in-place 更新。apply は `0 added, 1 changed, 0 destroyed`。
- 変更の前後の結果：`Explain what a binary search is in three short sentences, with a concrete example.` を同じ空の会話履歴で、講座 IAM から同じ Lambda へ直接送った。変更前は HTTP 200・入力16・出力93・`end_turn`・5,533.21 ms。変更後も HTTP 200・入力16だが、出力16・`max_tokens`・4,439.10 msで、例を含む前に文が途切れた。単発のため速度改善は断定しない。
- 戻し方と結果：元の `index.py` を復元し、新しい保存済み plan を検査して apply（再び `0 to add, 1 to change, 0 to destroy`）。AWS で元の Lambda コードのハッシュと上限512への復元を確認。同じ質問は HTTP 200・入力16・出力92・`end_turn`・5,363.13 ms。生成には揺らぎがあるので、93への一致ではなく設定・コードと停止理由の復元で判定した。

### 発展1 の記録

<!-- 発展1 まで進んだら書きます。API キーは書きません。 -->

- 接続先と、使ったモデル：
- API の仕様（認証・リクエストとレスポンスの形）：
- API キーの渡し方：
- 観測した失敗と、その原因・修正の根拠：
- 動作の結果（Lambda のログなど）：
- 元に戻した結果（発展2 に進む場合。plan の最後の行と、ログの `Using model:`）：

### 発展2 の記録

<!-- 発展2 まで進んだら書きます。plan やログは、必要な部分を貼り付けてかまいません（アカウント ID・メールアドレスは伏せます。plan は STEP 3 の手順 5 のコマンドの結果から貼ります）。 -->

- 2-1 判断の基準（Green を出す前に決めたもの）：
- 2-1 Green の変更：
- 2-1 各段階の plan の最後の行（エイリアス化・カナリア・切り替え・切り戻し）：
- 2-1 カナリアの結果（バージョンごとの回数、ログで見た違い）：
- 2-1 切り替えたか、切り戻したか、その理由：
- 2-1 切り戻しにかかった時間：
- 2-1 Terraform を通さずに切り戻したときの plan と、どちらにそろえたか：
- 2-2 使った AI と、指示（貼り付け）：
- 2-2 ① デプロイの報告と、自分の判断：
- 2-2 ② カナリアの状況の報告と、自分の判断：
- 2-2 ③ 切り替えの報告と、自分の判断：
- 2-2 AI の誤り・ルールに反した動き、自分で行った 2-1 との違い：

### 追加の実機診断（講座 AWS の Lambda 直接呼び出し）

- テスト入力：`Reply with exactly OK.`。アプリにデプロイした Lambda を、講座 IAM から直接呼び出した。
- Lambda のアプリ応答は HTTP 200、本文は `OK.`。ログで `Using model: us.amazon.nova-lite-v1:0` と講座の共有 Bedrock への切り替えを確認した。入力5、出力3、計8トークン。Lambda 実行時間は 4,762.04 ms。
- 確認範囲は Lambda → Bedrock → 応答。この直接呼び出しはブラウザ経由の試験とは別であり、ブラウザからのログインと質問への応答は受講者本人が確認した。

## 片付け

<!-- 宿題まで書き終え、もう AWS を使わないと決めたときに片付けて、この欄を書いて push します。
     期限を過ぎても発展を続ける場合は「後で行う」を選んで予定の時期を書き、片付けたらこの欄を書き直して push します。 -->

- 片付けの状況：後で行う（講座用アプリの利用が終わってから）。削除コマンドは未実行。
- `terraform destroy` の最後の行：
- state 用のバケットの削除（`delete-state-bucket.sh` の最後の行。バケット名に含まれるアカウント ID は伏せます）：
