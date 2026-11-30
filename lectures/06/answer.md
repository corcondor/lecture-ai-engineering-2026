# 第6回 解答

## 演習

<!-- [tool call] の行は、表示された行をそのまま貼り付けてください。終わらなかった STEP は、空欄のままでかまいません。 -->

- STEP 1 のツールの名前：
- STEP 2 の [tool call]：
- STEP 3 の [tool call]：
- STEP 4 の [tool call]：
- 気づき・疑問：

## 宿題

- 取り組んだレベル：発展
- 調査日：2026年11月30日
- やったこと：Codexの公式ドキュメントと講座の `app/mcp_servers.json`・読み込み側の実装を照らし合わせた。サーバーの追加や接続テストではなく、資料と設定例の比較を行った。

## 結果

| 比較項目 | 講座アプリ | Codex |
| --- | --- | --- |
| 設定の場所 | リポジトリ内の `app/mcp_servers.json` の `mcpServers` | `~/.codex/config.toml` の `[mcp_servers.<名前>]` |
| コマンドで起動 | `glossary` などに `command` と `args` を指定 | 対応するTOMLの表に `command` と `args` を指定。子プロセスを起動し、標準入出力（stdio）で通信 |
| URLで接続 | AWS Knowledgeの例のようにサーバー項目に `url` を指定 | 同じ表に `url` を指定。すでに動いているサーバーにStreamable HTTPで接続 |
| 適用範囲 | 講座アプリが読み込む、リポジトリ内の設定 | ホームディレクトリの設定は同じCodexホストのクライアントで共有。信頼済みのプロジェクトではリポジトリ内の `.codex/config.toml` で個別に設定可能 |

## 気づき・疑問

JSONとTOMLで記法が違っても、「自分の環境でコマンドを起動する」と「すでに動いているサーバーのURLに接続する」の区別は同じだった。一方、Codexでは設定を置く場所で適用範囲も変わる。複数のプロジェクトで使うサーバーはユーザー設定、特定の作業だけで使うサーバーはプロジェクト設定に分けられる。実際の接続・ツール呼び出しは今回の比較では行っていない。

## 参照資料

- [OpenAI公式：CodexのMCP設定](https://learn.chatgpt.com/docs/extend/mcp?surface=cli#configure-with-config-toml)
- [講座の設定ファイル](https://github.com/matsuolab/lecture-ai-engineering-2026/blob/lec06-start/app/mcp_servers.json)
- [講座の設定読み込み側](https://github.com/matsuolab/lecture-ai-engineering-2026/blob/lec06-start/app/mcp_agent.py)
