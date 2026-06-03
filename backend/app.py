from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from controllers.api import router
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="NeoResearch AI Assistant",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api", tags=["Research Assistant"])


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "NeoResearch",
        "version": "1.0.0"
    }

frontend_path = os.path.join(
    os.path.dirname(__file__),
    "../frontend"
)

if os.path.exists(frontend_path):
    app.mount(
        "/app",
        StaticFiles(directory=frontend_path, html=True),
        name="frontend"
    )