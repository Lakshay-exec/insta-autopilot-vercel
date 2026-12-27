# insta-autopilot-vercel

A **100% generic, code-only** serverless Instagram automation engine for **Vercel**. Zero hardcoded niches, accounts, or secrets in Git — fork or deploy this **same repo** to as many Vercel projects/accounts as you want, bring your own `GEMINI_API_KEY`, and run everything from **Telegram**.

## Features
- **Conversational Gemini Setup in Telegram:** Chat naturally about your niche, voice, tone rules, hashtags, visual sources, and cadence — the bot saves your config privately inside Vercel Blob (or R2).
- **Upload Your Own Posts & Reels + Best-Time Scheduler:** Send any **photo** or **video/Reel** directly to your Telegram bot. It stages the media in Vercel Blob/R2, optionally writes/polishes the caption using your **own Instagram analytics**, picks the best upcoming UTC hour from Insights, and publishes automatically via **Vercel Schedules** (`publish-due-uploads` every 30 min).
- **Feed + Reels Analytics:** Analyzes both Feed posts and Reels via Graph API (`reach`, `views`, `saved`, `shares`, `comments`) to surface winning hooks, caption tips, format scores, and best posting hours.
- **24-Hour Auto-Comment Liker:** Automatically runs right after **every** published Post or Reel (manual upload or AI-generated), calling official Meta Graph API `POST /{ig-user-id}/likes` on all comments & replies from the past 24 hours (skipping your own account and already-liked IDs, throttled cleanly below Meta's 50 req / 5s limit).
- **24/7 Webhook Comment Replies:** Official HMAC-SHA256 verified Meta Webhook handler powered by Gemini.
- **Approval Queue & Rejection Learning:** Optional AI-generated drafts with Telegram approve/reject feedback loop and 20-sample daily batch picker.

---

## Quickstart (3 Steps)

### 1. Deploy to Vercel
Import this repo into Vercel and attach a **Vercel Blob** store (`BLOB_READ_WRITE_TOKEN`).

### 2. Add Environment Variables
- `GEMINI_API_KEY` — from [Google AI Studio](https://aistudio.google.com/)
- `TELEGRAM_BOT_TOKEN` — from `@BotFather`
- `TELEGRAM_ACCESS_PASSKEY` — private one-time passkey for your chat
- `IG_ACCESS_TOKEN`, `IG_USER_ID`, `IG_USERNAME`, `META_APP_SECRET`
- `CRON_SECRET` — random secret protecting scheduled endpoints
- `AUTO_LIKE_COMMENTS_24H=true`

**Required Meta Permissions:**
`instagram_basic`, `instagram_content_publish`, `instagram_manage_comments`, **`instagram_manage_engagement`** *(for 24h comment liking)*, `instagram_manage_insights`, `pages_show_list`, `pages_read_engagement`.

### 3. Connect Telegram & Start Chatting
1. Call Telegram `setWebhook` pointing to `https://<your-app>.vercel.app/api/telegram`.
2. Send `/start <YOUR_PASSKEY>` to your bot.
3. **Just chat with it** — describe your niche, tone, posting style, hashtags, and schedule, or drop a photo/Reel right into the chat to auto-schedule it at your best time!

### Telegram Commands & Buttons
- **Any natural message** → Gemini updates your niche/voice/schedule or answers strategy questions
- **Send Photo / Video (Reel)** → Queues at your analytics-backed best posting time with `Publish Now` / `Polish Caption` / `Cancel`
- `📊 Analytics` / `/insights` — Feed + Reel audit, winning hooks, caption tips & best UTC hours
- `❤️ Like 24h Comments` / `/like24h` — Manual 24h comment-liker sweep
- `✨ Generate New` — Generate an AI draft on demand
- `📅 Scheduled Posts` — Preview queued drafts
- `/setup` — Quick button menu

---

## Endpoints
| Endpoint | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /api/health` | Public | Health check |
| `POST /api/telegram` | Telegram webhook | Chat setup, uploads, approvals & commands |
| `GET/POST /api/webhook` | Meta HMAC | 24/7 comment reply webhook |
| `GET/POST /api/publish-due` | `Bearer <CRON_SECRET>` | Publishes due uploaded photos/Reels |
| `GET/POST /api/autopost` | `Bearer <CRON_SECRET>` | Runs scheduled AI slot pipeline |
| `GET/POST /api/like-comments-24h` | `Bearer <CRON_SECRET>` | Sweeps & likes comments from past 24h |
| `GET /api/insights` | `Bearer <CRON_SECRET>` | Runs Feed + Reel analytics audit |

## License
MIT
