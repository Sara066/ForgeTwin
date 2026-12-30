from fastapi import FastAPI

from backend.api.routes.bearing_routes import router as bearing_router
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="ForgeTwin API",
    description="Bearing Condition Monitoring and Digital Twin API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {
        "message": "ForgeTwin API is running",
        "status": "online"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


app.include_router(
    bearing_router,
    prefix="/api/v1"
)