# insta-autopilot-vercel

Open-source, serverless Python + FastAPI automation system built to deploy natively on **Vercel**. It researches daily niche trends, audits Instagram Insights with Gemini 2.5 Flash, color-grades imagery (`.cube` 3D LUTs or procedural filmic split-toning), composites `1080x1350` (4:5) static and carousel slides using pure Pillow + bundled editorial `.ttf` fonts, publishes 4x daily via **Vercel Cron** + **Instagram Graph API v22.0**, and replies 24/7 to incoming comments via **Meta Webhooks**.

## Why Vercel-Native?
- **Serverless-Safe Bundle:** Zero Playwright, Puppeteer, or `rembg` binaries. Pure Pillow + NumPy + FastAPI keeps the Python bundle lean and well under Vercel's 500 MB limit.
- **Official APIs Only:** Uses Meta Graph API `v22.0` (`/media`, `/media_publish`, `/insights`, `/comments`, `/replies`) with zero unofficial mobile APIs or comment-liking endpoints.
- **Non-Reels Feed Only:** Publishes `1080x1350` single quote/editorial cards and `CAROUSEL` multi-slide posts.
- **Zero Git State Leaks:** `state.json` and `performance_brief.json` live privately inside Cloudflare R2. Temporary slide JPEGs are staged in R2 during publishing and deleted immediately after `media_publish`.

---

## Quickstart for New Users (3 Steps -> Configure Everything in Telegram)

1. **Fork & Deploy to Vercel:** Import this repo into Vercel and enable **Vercel Blob** (`BLOB_READ_WRITE_TOKEN`) — zero credit card required.
2. **Add Minimal Vercel Env Vars:**
   - `GEMINI_API_KEY` — gives your bot its creative brain (10-pass self-critique + Vision image selector + auto-rotation)
   - `TELEGRAM_BOT_TOKEN` — create a bot via `@BotFather` in Telegram
   - `TELEGRAM_ACCESS_PASSKEY` — your private one-time passkey so only you control the bot
   - `REQUIRE_TELEGRAM_APPROVAL=true` — enables 24-hour pre-publish approval & rejection learning
   - `CRON_SECRET` — random secret protecting Vercel Cron endpoints
3. **Register Your Telegram Webhook & Run `/setup`:**
   - Call Telegram `setWebhook` once pointing to `https://<your-vercel-app>.vercel.app/api/telegram`.
   - Open your bot in Telegram and send `/start <YOUR_PASSKEY>` (remembered permanently after the first time!).
   - Send `/setup` to configure **everything else inside Telegram**:
     - **Niche & Vibe** (e.g. cinematic game quotes, mindset, custom topics)
     - **Post Format** (`SINGLE`, `CAROUSEL`, or `MIX`)
     - **Daily Frequency** (`1`, `2`, or `4` posts/day)
     - **AI Quality Passes** (`10x` iterative Gemini self-critique, `5x`, or `1x`)
     - **Instagram Credentials** (`IG_USER_ID|IG_ACCESS_TOKEN|@username`, or set via Vercel env)

### Telegram Bot Controls
- **`✨ Generate New`** — Generates a fresh post using your 10x AI critique + compounding learning playbook and sends it for approval.
- **`📅 Scheduled Posts`** — Shows full image/carousel previews for every approved & pending post in your queue.
- **`🎯 Fix Carousel Slide`** — Point out one specific slide in a carousel, share what to fix, and regenerate only that slide.
- **`✅ Approve` / `❌ Reject`** — Approved posts publish automatically on schedule; rejected posts ask for an optional reason (or tap `⏭️ Skip Reason`), compound your feedback into future generations, and auto-clean finished messages from chat.

---

## Repository Structure

```text
insta-autopilot-vercel/
├── api/
│   └── index.py              # FastAPI entrypoint (/api/autopost, /api/webhook, /api/health)
├── assets/
│   ├── fonts/                # Bundled open-source .ttf fonts (Instrument Serif, Plus Jakarta Sans, JetBrains Mono)
│   └── luts/                 # Custom .cube 3D LUT files
├── src/
│   ├── config.py             # Env & niche settings loader
│   ├── insights.py           # Graph API insights + Gemini 2.5 Flash performance auditor
│   ├── trends.py             # RSS + Reddit JSON + topic seeds + deduplication
│   ├── content_planner.py    # Structured JSON PostPackage generator
│   ├── image_sourcing.py     # Pexels / Unsplash / Gemini Imagen visual sourcing
│   ├── color_grade.py        # 4:5 Lanczos crop, LUT/procedural grade, vignette & grain
│   ├── renderer.py           # Pure Pillow 1080x1350 editorial typography compositor
│   ├── storage.py            # Cloudflare R2 (boto3) slide staging & private state sync
│   ├── publisher.py          # 3-step Graph API v22.0 single & carousel publisher
│   └── comment_replier.py    # Meta HMAC-SHA256 webhook verifier + Gemini comment replier
├── tests/
│   └── test_pipeline.py
└── vercel.json               # Fluid Compute maxDuration=300 + 4 daily cron slots
```

---

## Deployment & Setup Guide

### 1. Cloudflare R2 Setup
1. Create a public-read bucket (e.g. `insta-autopilot-media`) with a custom domain or `r2.dev` URL (`R2_PUBLIC_BASE_URL`) for temporary slide hosting during publishing.
2. Create a **private** bucket (e.g. `insta-autopilot-private`) for `R2_STATE_BUCKET_NAME` so `state.json` and `performance_brief.json` are never publicly accessible.
3. Generate an R2 API token with **Object Read & Write** permissions (`R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`).

### 2. Meta App & Permanent System User Token (`v22.0`)
To avoid refreshing a 60-day user token:
1. Connect your Instagram Professional (Business/Creator) account to a Facebook Page inside **Meta Business Manager** (`business.facebook.com`).
2. Create an app at [Meta for Developers](https://developers.facebook.com/) with **Instagram Graph API** and link it to your Business Portfolio.
3. In **Meta Business Settings -> Users -> System Users**, create an **Admin System User**, assign your **App**, **Facebook Page**, and **Instagram Account** as assets, and generate a **Never-Expiring (Permanent) System User Token** with:
   - `instagram_basic`, `instagram_content_publish`, `instagram_manage_comments`, `instagram_manage_insights`, `pages_show_list`, `pages_read_engagement`
4. Set `IG_ACCESS_TOKEN`, `IG_USER_ID`, `IG_USERNAME`, `META_APP_SECRET` (for webhook HMAC), and keep `AUTO_REFRESH_TOKEN=false` so your permanent token is never overwritten.

### 3. Deploy to Vercel
1. Push this repository to GitHub and import it into **Vercel**.
2. Add all variables from `.env.example` in **Vercel -> Project Settings -> Environment Variables**, including a strong random `CRON_SECRET` and `WEBHOOK_VERIFY_TOKEN`.
3. `vercel.json` configures `maxDuration: 300` for `api/index.py` and 4 daily cron invocations (`/api/autopost?slot=1` through `slot=4`). Vercel automatically sends `Authorization: Bearer <CRON_SECRET>` on cron requests.

### 4. Meta Webhooks (24/7 Comment Replies)
1. In your Meta App Dashboard -> **Webhooks** (Instagram), set:
   - **Callback URL:** `https://<your-vercel-domain>/api/webhook`
   - **Verify Token:** `<WEBHOOK_VERIFY_TOKEN>`
2. Subscribe to the `comments` field. Incoming `POST /api/webhook` requests are verified via `X-Hub-Signature-256` using `META_APP_SECRET`.

### 5. Custom `.cube` 3D LUTs
Drop any `.cube` 3D LUT file into `assets/luts/` (and optionally set `LUT_FILENAME`). When empty, `src/color_grade.py` runs its procedural filmic S-curve + cool-teal shadow / warm-highlight split tone + `0.88` desaturation + vignette + grain.

---

## Local Development & Testing

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
pytest -v

# Start FastAPI locally and test dry-run rendering into /tmp:
uvicorn api.index:app --reload
# Visit: http://127.0.0.1:8000/api/autopost?dry_run=true
```
