from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.inference import Translator


app = FastAPI(title="English to Urdu Translator", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class TranslationResponse(BaseModel):
    translation: str


translator: Translator | None = None
model_error: str | None = None


@app.on_event("startup")
def load_model() -> None:
    global translator, model_error
    try:
        translator = Translator()
        model_error = None
    except (FileNotFoundError, OSError, RuntimeError, KeyError) as error:
        translator = None
        model_error = str(error)


@app.post("/translate", response_model=TranslationResponse)
def translate(request: TranslationRequest) -> TranslationResponse:
    if translator is None:
        raise HTTPException(status_code=503, detail="Model is not ready")
    try:
        return TranslationResponse(translation=translator.translate(request.text))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/health")
def health() -> dict[str, str]:
    if translator is not None:
        return {"status": "ok"}
    return {"status": "not_ready", "detail": model_error or "Loading model"}


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
