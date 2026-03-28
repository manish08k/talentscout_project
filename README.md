# TalentScout AI — Full Stack Deployment Guide

## Architecture
```
Flutter Web (GitHub Pages / Netlify)
        ↕ HTTPS REST API
FastAPI Backend (Render.com)
        ↕
PostgreSQL (Render free DB) + FAISS (in-memory, persisted to /tmp)
        ↕
Anthropic Claude API (claude-sonnet-4-5)
        ↕
MCP Tools (retrieve_questions, save_profile, advance_stage)
```

---

## STEP 1 — Deploy Backend to Render

### 1a. Push backend to GitHub
```bash
cd talentscout/backend
git init
git add .
git commit -m "TalentScout backend"
git remote add origin https://github.com/YOUR_USERNAME/talentscout-backend.git
git push -u origin main
```

### 1b. Create Render account
Go to https://render.com and sign up free.

### 1c. Create PostgreSQL database on Render
1. Dashboard → New → PostgreSQL
2. Name: `talentscout-db`
3. Plan: Free
4. Click **Create Database**
5. Copy the **Internal Database URL** — you need it in step 1d

### 1d. Create Web Service on Render
1. Dashboard → New → Web Service
2. Connect your GitHub repo
3. Settings:
   - **Name**: talentscout-api
   - **Runtime**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `python main.py`
4. Environment Variables → Add:
   - `ANTHROPIC_API_KEY` = your Anthropic API key (get from https://console.anthropic.com)
   - `DATABASE_URL` = paste the Internal Database URL from step 1c
   - `PORT` = `8000`
5. Click **Deploy**

Wait ~3 minutes. Your API will be live at:
`https://talentscout-api.onrender.com`

Test it: `curl https://talentscout-api.onrender.com/health`
Should return: `{"status":"healthy"}`

---

## STEP 2 — Update Flutter with your Backend URL

Open `frontend/lib/services/api_service.dart` and change line 8:
```dart
// BEFORE:
const String kBaseUrl = 'https://talentscout-api.onrender.com';

// AFTER (replace with your actual Render URL):
const String kBaseUrl = 'https://YOUR-APP-NAME.onrender.com';
```

---

## STEP 3 — Deploy Flutter Web

### Option A: GitHub Pages (free, recommended)

```bash
cd talentscout/frontend

# Install Flutter (if not installed)
# https://docs.flutter.dev/get-started/install

# Build for web
flutter build web --release --base-href /talentscout/

# Push to GitHub
git init
git add .
git commit -m "TalentScout Flutter Web"
git remote add origin https://github.com/YOUR_USERNAME/talentscout-frontend.git
git push -u origin main
```

Then on GitHub:
1. Settings → Pages
2. Source: Deploy from branch → `main` → `/docs` folder
   OR use GitHub Actions (see below)

### Option B: Netlify (easiest, recommended for Flutter)

```bash
flutter build web --release

# Drag and drop the build/web folder to netlify.com/drop
# Your app is live instantly at https://random-name.netlify.app
```

### Option C: Firebase Hosting (fastest CDN)
```bash
npm install -g firebase-tools
firebase login
firebase init hosting
# Public dir: build/web
# Single page app: yes
flutter build web --release
firebase deploy
```

---

## STEP 4 — Access on Any Device

After deployment your app is accessible at your Flutter hosting URL on:
- Any browser (Chrome, Safari, Firefox)
- Mobile phones (iOS Safari, Android Chrome)
- Tablets, desktops

No app store needed. Works as a Progressive Web App (PWA).

---

## Local Development

### Backend
```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install deps
pip install -r requirements.txt

# Set env vars
export ANTHROPIC_API_KEY=sk-ant-...
export DATABASE_URL=postgresql+asyncpg://postgres:password@localhost:5432/talentscout

# Run PostgreSQL locally (using Docker)
docker run -d --name postgres \
  -e POSTGRES_PASSWORD=password \
  -e POSTGRES_DB=talentscout \
  -p 5432:5432 postgres:16

# Start backend
python main.py
# API running at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### Frontend
```bash
cd frontend
flutter pub get
flutter run -d chrome
# Or for any device:
flutter run -d web-server --web-port 3000
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Health check |
| POST | /api/sessions/ | Create new session |
| GET | /api/sessions/ | List all sessions |
| GET | /api/sessions/{id} | Get session |
| GET | /api/sessions/{id}/messages | Get messages |
| POST | /api/chat/start | Start interview |
| POST | /api/chat/message | Send message |
| GET | /api/analytics/summary | Analytics |
| POST | /mcp/ | MCP JSON-RPC endpoint |

---

## MCP Tools Available

| Tool | Description |
|------|-------------|
| `retrieve_questions` | FAISS semantic search for questions |
| `save_candidate_profile` | Update candidate data in PostgreSQL |
| `advance_stage` | Move interview to next stage |
| `get_session_context` | Get full session state |

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | Yes | From console.anthropic.com |
| `DATABASE_URL` | Yes | PostgreSQL connection string |
| `PORT` | No | Default 8000 |

---

## Troubleshooting

**Backend shows "Application error" on Render:**
- Check Logs tab in Render dashboard
- Verify DATABASE_URL is set correctly
- Verify ANTHROPIC_API_KEY is valid

**Flutter app shows "Backend offline":**
- Visit your Render URL directly in browser
- Render free tier spins down after 15min — first request takes ~30s to wake up
- Check CORS — the backend allows all origins by default

**FAISS index not loading:**
- First startup builds the FAISS index (takes ~30s)
- Index is cached in /tmp — persists for the life of the Render instance
- Questions are seeded to PostgreSQL on first boot

**Flutter web CORS errors:**
- Backend has CORS `allow_origins=["*"]` — should work everywhere
- If using a custom domain, no extra config needed
