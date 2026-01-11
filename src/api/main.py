# ============================================================
# src/api/main.py
# FastAPI Application Entry Point
# ============================================================

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.db.connection import init_db, close_db
from src.api.routes import cv_router, jobs_router, chat_router, reviews_router, repositories_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan."""
    # Startup
    await init_db()
    yield
    # Shutdown
    await close_db()


# ─────────────────────────────────────────────────────────────
# APPLICATION
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="KozoFlow AI Service",
    description="AI-powered CV Analysis Service",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(cv_router, prefix="/api/v1")
app.include_router(jobs_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(reviews_router, prefix="/api/v1")
app.include_router(repositories_router, prefix="/api/v1")

