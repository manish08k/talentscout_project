"""Analytics and dashboard data."""
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from database import get_db, Session, Message

router = APIRouter()

@router.get("/summary")
async def get_summary(db: AsyncSession = Depends(get_db)):
    total = await db.scalar(select(func.count()).select_from(Session))
    active = await db.scalar(select(func.count()).select_from(Session).where(Session.status == "active"))
    concluded = await db.scalar(select(func.count()).select_from(Session).where(Session.status == "concluded"))
    total_msgs = await db.scalar(select(func.count()).select_from(Message))

    result = await db.execute(select(Session.level, func.count()).group_by(Session.level))
    by_level = {row[0]: row[1] for row in result.fetchall()}

    result2 = await db.execute(select(Session.stage, func.count()).group_by(Session.stage))
    by_stage = {str(row[0]): row[1] for row in result2.fetchall()}

    return {
        "total_sessions": total or 0,
        "active_sessions": active or 0,
        "concluded_sessions": concluded or 0,
        "total_messages": total_msgs or 0,
        "by_level": by_level,
        "by_stage": by_stage,
    }
