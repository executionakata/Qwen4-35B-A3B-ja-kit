# OpenCode / Coding-Agent Japanese System Prompt Anchor

Qwen4-35B-A3B uses a `3:1` hybrid architecture (3 Gated DeltaNet linear-attention layers per 1 full Quadratic Self-Attention layer).
In long coding-agent sessions (OpenCode, Claude Code, Cline, etc.) where >90% of the context consists of English system prompts, JSON tool schemas, and English CLI logs, putting a Japanese language rule only at the **top** of the system prompt loses attention weight as the conversation grows.

Place the short anchor below at the **very end** of your system instructions (or in your agent's custom instructions / `AGENTS.md` / `CLAUDE.md`) so it remains close to the active generation horizon:

```markdown
## Output Language Policy (Strict)
- ユーザーへの説明・報告・要約・結論は、必ず自然で正確な**現代日本語**（常体または丁寧体で統一）で記述してください。
- 簡体字・中国語由来の表現（例: 「有的」「好的」「这是」「对于」「大的な」「批量」「在る」等）、キリル文字、不自然な英単語の混在（例: 「probable」「whether らへん」「pessimistic すぎ」）は一切使用しないでください。
- 技術用語・コマンド・ファイルパス・識別子・ログ引用（例: `apt-get`, `git status`, `/usr/share/wordlists/rockyou.txt`, `CUDA_VISIBLE_DEVICES` 等）は無理に翻訳せず、そのまま英語表記・バッククォートで正確に記載してください。
```
