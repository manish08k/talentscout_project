"""Session management routes."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from pydantic import BaseModel
from typing import Optional
import uuid
from datetime import datetime

from database import get_db, Session, Message

router = APIRouter()

class CreateSessionResponse(BaseModel):
    session_id: str
    created_at: str

class SessionDetail(BaseModel):
    id: str
    stage: int
    level: str
    status: str
    profile: dict
    tech_order: list
    questions_asked: list
    created_at: str

@router.post("/", response_model=CreateSessionResponse)
async def create_session(db: AsyncSession = Depends(get_db)):
    sid = f"ts_{uuid.uuid4().hex[:12]}"
    session = Session(
        id=sid,
        stage=0,
        level="junior",
        status="active",
        profile={},
        tech_order=[],
        questions_asked=[],
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )
    db.add(session)
    await db.commit()
    return CreateSessionResponse(session_id=sid, created_at=session.created_at.isoformat())

@router.get("/{session_id}", response_model=SessionDetail)
async def get_session(session_id: str, db: AsyncSession = Depends(get_db)):
    sess = await db.get(Session, session_id)
    if not sess:
        raise HTTPException(404, "Session not found")
    return SessionDetail(
        id=sess.id, stage=sess.stage, level=sess.level, status=sess.status,
        profile=sess.profile or {}, tech_order=sess.tech_order or [],
        questions_asked=sess.questions_asked or [],
        created_at=sess.created_at.isoformat() if sess.created_at else "",
    )

@router.get("/")
async def list_sessions(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Session).order_by(Session.created_at.desc()).limit(50)
    )
    sessions = result.scalars().all()
    return [
        {
            "id": s.id, "stage": s.stage, "level": s.level, "status": s.status,
            "profile": s.profile or {}, "tech_order": s.tech_order or [],
            "questions_asked_count": len(s.questions_asked or []),
            "created_at": s.created_at.isoformat() if s.created_at else "",
        }
        for s in sessions
    ]

@router.get("/{session_id}/messages")
async def get_messages(session_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Message).where(Message.session_id == session_id).order_by(Message.id)
    )
    msgs = result.scalars().all()
    return [{"role": m.role, "content": m.content, "id": m.id} for m in msgs]

@router.delete("/{session_id}")
async def delete_session(session_id: str, db: AsyncSession = Depends(get_db)):
    sess = await db.get(Session, session_id)
    if not sess:
        raise HTTPException(404, "Session not found")
    await db.delete(sess)
    await db.commit()
    return {"status": "deleted"}
