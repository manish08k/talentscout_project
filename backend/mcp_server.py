"""
MCP (Model Context Protocol) server — exposes tools that Claude can call
during the interview to perform structured actions.
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Any, Dict, List, Optional
import json

mcp_router = APIRouter()

# ── MCP Tool Definitions ──────────────────────────────────────────────────
MCP_TOOLS = [
    {
        "name": "retrieve_questions",
        "description": "Retrieve relevant interview questions from FAISS RAG for a given tech and level",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tech": {"type": "string", "description": "Technology name e.g. python, react, sql"},
                "level": {"type": "string", "enum": ["beginner", "junior", "mid", "senior"]},
                "already_asked": {"type": "array", "items": {"type": "string"}, "description": "Questions already asked"},
                "count": {"type": "integer", "default": 3},
            },
            "required": ["tech", "level"],
        },
    },
    {
        "name": "save_candidate_profile",
        "description": "Save or update candidate profile fields in the database",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "name": {"type": "string"},
                "email": {"type": "string"},
                "phone": {"type": "string"},
                "location": {"type": "string"},
                "experience": {"type": "string"},
                "positions": {"type": "string"},
                "tech_stack": {"type": "string"},
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "advance_stage",
        "description": "Advance the interview stage (0=greeting, 1=profile, 2=technical, 3=complete)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "new_stage": {"type": "integer", "minimum": 0, "maximum": 3},
            },
            "required": ["session_id", "new_stage"],
        },
    },
    {
        "name": "get_session_context",
        "description": "Get full session context including profile, stage, and recent messages",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
            },
            "required": ["session_id"],
        },
    },
]

class MCPRequest(BaseModel):
    jsonrpc: str = "2.0"
    id: Optional[Any] = None
    method: str
    params: Optional[Dict] = None

class MCPResponse(BaseModel):
    jsonrpc: str = "2.0"
    id: Optional[Any] = None
    result: Optional[Any] = None
    error: Optional[Dict] = None

@mcp_router.post("/")
async def mcp_endpoint(request: MCPRequest):
    """Main MCP JSON-RPC endpoint."""
    if request.method == "initialize":
        return MCPResponse(
            id=request.id,
            result={
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "talentscout-mcp", "version": "1.0.0"},
            }
        )

    elif request.method == "tools/list":
        return MCPResponse(id=request.id, result={"tools": MCP_TOOLS})

    elif request.method == "tools/call":
        params = request.params or {}
        tool_name = params.get("name")
        args = params.get("arguments", {})
        result = await execute_tool(tool_name, args)
        return MCPResponse(id=request.id, result={"content": [{"type": "text", "text": json.dumps(result)}]})

    else:
        return MCPResponse(
            id=request.id,
            error={"code": -32601, "message": f"Method not found: {request.method}"}
        )

async def execute_tool(tool_name: str, args: Dict) -> Dict:
    """Execute a named MCP tool."""
    if tool_name == "retrieve_questions":
        from rag_engine import get_rag
        rag = get_rag()
        tech = args.get("tech", "python")
        level = args.get("level", "junior")
        already_asked = args.get("already_asked", [])
        count = args.get("count", 3)
        questions = rag.retrieve(tech, level, already_asked, top_k=count)
        return {"questions": questions, "count": len(questions)}

    elif tool_name == "save_candidate_profile":
        from database import AsyncSessionLocal, Session
        from sqlalchemy import select
        session_id = args.get("session_id")
        if not session_id:
            return {"error": "session_id required"}
        async with AsyncSessionLocal() as db:
            sess = await db.get(Session, session_id)
            if not sess:
                return {"error": "session not found"}
            profile = dict(sess.profile or {})
            for field in ["name", "email", "phone", "location", "experience", "positions", "tech_stack"]:
                if field in args and args[field]:
                    profile[field] = args[field]
            sess.profile = profile
            await db.commit()
        return {"status": "saved", "profile": profile}

    elif tool_name == "advance_stage":
        from database import AsyncSessionLocal, Session
        session_id = args.get("session_id")
        new_stage = args.get("new_stage")
        async with AsyncSessionLocal() as db:
            sess = await db.get(Session, session_id)
            if not sess:
                return {"error": "session not found"}
            sess.stage = new_stage
            if new_stage == 3:
                sess.status = "concluded"
            await db.commit()
        return {"status": "advanced", "stage": new_stage}

    elif tool_name == "get_session_context":
        from database import AsyncSessionLocal, Session, Message
        from sqlalchemy import select
        session_id = args.get("session_id")
        async with AsyncSessionLocal() as db:
            sess = await db.get(Session, session_id)
            if not sess:
                return {"error": "session not found"}
            msgs_result = await db.execute(
                select(Message).where(Message.session_id == session_id).order_by(Message.id.desc()).limit(10)
            )
            msgs = msgs_result.scalars().all()
            return {
                "session_id": session_id,
                "stage": sess.stage,
                "level": sess.level,
                "profile": sess.profile,
                "tech_order": sess.tech_order,
                "questions_asked": sess.questions_asked[-5:],
                "recent_messages": [{"role": m.role, "content": m.content[:200]} for m in reversed(msgs)],
            }

    else:
        return {"error": f"Unknown tool: {tool_name}"}
