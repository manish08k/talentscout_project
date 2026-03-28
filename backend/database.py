"""
PostgreSQL database setup using asyncpg + SQLAlchemy async
"""
import os
import asyncpg
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import String, Integer, Text, DateTime, JSON, Float, func
from datetime import datetime
from typing import Optional
import json

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:password@localhost:5432/talentscout"
).replace("postgresql://", "postgresql+asyncpg://")

engine = create_async_engine(DATABASE_URL, echo=False, pool_pre_ping=True)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)

class Base(DeclarativeBase):
    pass

class Session(Base):
    __tablename__ = "sessions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    stage: Mapped[int] = mapped_column(Integer, default=0)
    level: Mapped[str] = mapped_column(String(20), default="junior")
    status: Mapped[str] = mapped_column(String(20), default="active")
    profile: Mapped[dict] = mapped_column(JSON, default=dict)
    tech_order: Mapped[list] = mapped_column(JSON, default=list)
    questions_asked: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=func.now(), onupdate=func.now())

class Message(Base):
    __tablename__ = "messages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=func.now())

class QuestionVector(Base):
    __tablename__ = "question_vectors"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tech: Mapped[str] = mapped_column(String(50), index=True)
    level: Mapped[str] = mapped_column(String(20), index=True)
    question_type: Mapped[str] = mapped_column(String(30))
    question_text: Mapped[str] = mapped_column(Text)
    faiss_index: Mapped[int] = mapped_column(Integer)  # position in FAISS index

async def get_db():
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()

async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("✅ Database tables created")
    await seed_question_vectors()

async def seed_question_vectors():
    """Seed questions into PostgreSQL if not already present."""
    from rag_engine import RAGEngine
    rag = RAGEngine()
    async with AsyncSessionLocal() as session:
        from sqlalchemy import select, func as sqlfunc
        count = await session.scalar(select(sqlfunc.count()).select_from(QuestionVector))
        if count and count > 0:
            print(f"✅ {count} questions already in DB, skipping seed")
            return
        questions = rag.get_all_questions()
        for i, q in enumerate(questions):
            session.add(QuestionVector(
                tech=q["tech"],
                level=q["level"],
                question_type=q["type"],
                question_text=q["q"],
                faiss_index=i,
            ))
        await session.commit()
        print(f"✅ Seeded {len(questions)} questions into PostgreSQL")
