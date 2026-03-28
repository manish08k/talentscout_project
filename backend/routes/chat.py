"""Main chat route — handles all interview messages."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from pydantic import BaseModel
from typing import List, Optional
import re
from datetime import datetime

from database import get_db, Session, Message
from ai_engine import get_alex_reply, detect_stage, get_level, build_tech_order, normalize_tech
from rag_engine import get_rag

router = APIRouter()

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    reply: str
    stage: int
    level: str
    profile: dict
    tech_order: list
    questions_asked_count: int

class StartRequest(BaseModel):
    session_id: str

@router.post("/start", response_model=ChatResponse)
async def start_chat(req: StartRequest, db: AsyncSession = Depends(get_db)):
    """Send initial greeting message to start the interview."""
    sess = await db.get(Session, req.session_id)
    if not sess:
        raise HTTPException(404, "Session not found")

    init_msg = "Hello, I'm here for the TalentScout screening."
    user_msg = Message(session_id=req.session_id, role="user", content=init_msg)
    db.add(user_msg)

    session_data = {
        "id": sess.id, "stage": sess.stage, "level": sess.level,
        "profile": sess.profile or {}, "tech_order": sess.tech_order or [],
        "questions_asked": sess.questions_asked or [],
    }
    reply = await get_alex_reply([{"role": "user", "content": init_msg}], session_data, {})

    ai_msg = Message(session_id=req.session_id, role="assistant", content=reply)
    db.add(ai_msg)

    new_stage = detect_stage(reply, sess.stage)
    sess.stage = new_stage
    sess.updated_at = datetime.utcnow()
    await db.commit()

    return ChatResponse(
        reply=reply, stage=new_stage, level=sess.level,
        profile=sess.profile or {}, tech_order=sess.tech_order or [],
        questions_asked_count=len(sess.questions_asked or []),
    )

@router.post("/message", response_model=ChatResponse)
async def send_message(req: ChatRequest, db: AsyncSession = Depends(get_db)):
    sess = await db.get(Session, req.session_id)
    if not sess:
        raise HTTPException(404, "Session not found")
    if sess.stage == 3:
        raise HTTPException(400, "Session already concluded")

    # Fetch message history
    hist_result = await db.execute(
        select(Message).where(Message.session_id == req.session_id).order_by(Message.id)
    )
    history = hist_result.scalars().all()
    messages = [{"role": m.role, "content": m.content} for m in history]
    messages.append({"role": "user", "content": req.message})

    # Save user message
    user_msg = Message(session_id=req.session_id, role="user", content=req.message)
    db.add(user_msg)

    # ── Smart profile extraction ──────────────────────────────────────────
    profile = dict(sess.profile or {})
    tech_order = list(sess.tech_order or [])
    level = sess.level

    text = req.message.strip()

    # Email extraction
    email_match = re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", text, re.I)
    if email_match and not profile.get("email"):
        profile["email"] = email_match.group(0)

    # Phone extraction
    phone_match = re.search(r"\+?[\d][\d\s\-().]{7,14}[\d]", text)
    if phone_match and not profile.get("phone"):
        profile["phone"] = phone_match.group(0).strip()

    # Experience detection → update level
    if not profile.get("experience") and re.search(r"\d+\s*(yr|year|exp)|fresher|fresh|intern|student|graduate", text, re.I):
        profile["experience"] = text
        level = get_level(text)

    # Tech stack detection
    if not profile.get("tech_stack") and sess.stage <= 1:
        parts = re.split(r"[,;|]+", text)
        from rag_engine import QUESTION_BANK
        recognized = [p.strip() for p in parts if normalize_tech(p.strip()) in QUESTION_BANK]
        if len(recognized) >= 1 or (len(parts) >= 2 and len(text) > 5):
            order = build_tech_order(text)
            if order:
                tech_order = order
                profile["tech_stack"] = text
                level = get_level(profile.get("experience", "")) if profile.get("experience") else level

    # ── RAG retrieval ────────────────────────────────────────────────────
    already_asked = list(sess.questions_asked or [])
    rag = get_rag()
    rag_questions = {}
    if tech_order:
        rag_questions = rag.get_questions_for_prompt(tech_order, level, already_asked)

    # ── Call Claude ──────────────────────────────────────────────────────
    session_data = {
        "id": sess.id, "stage": sess.stage, "level": level,
        "profile": profile, "tech_order": tech_order, "questions_asked": already_asked,
    }
    reply = await get_alex_reply(messages, session_data, rag_questions)

    # Save AI response
    ai_msg = Message(session_id=req.session_id, role="assistant", content=reply)
    db.add(ai_msg)

    # Update session
    new_stage = detect_stage(reply, sess.stage)
    if (sess.stage == 2 or new_stage == 2) and "?" in reply:
        already_asked.append(reply[-200:])

    sess.stage = new_stage
    sess.level = level
    sess.profile = profile
    sess.tech_order = tech_order
    sess.questions_asked = already_asked[-20:]  # keep last 20
    sess.status = "concluded" if new_stage == 3 else "active"
    sess.updated_at = datetime.utcnow()
    await db.commit()

    return ChatResponse(
        reply=reply, stage=new_stage, level=level,
        profile=profile, tech_order=tech_order,
        questions_asked_count=len(already_asked),
    )
