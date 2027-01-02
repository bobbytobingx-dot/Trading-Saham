import asyncio
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NORTHSTAR_DB_PATH", "/tmp/northstar.db")
import main as core

core.DB_PATH = Path(os.environ.get("NORTHSTAR_DB_PATH", "/tmp/northstar.db"))
core.init_db()
app = FastAPI(title="Northstar Market Terminal")

@app.get("/")
@app.get("/index.html")
def home():
    return FileResponse(ROOT / "index.html", media_type="text/html; charset=utf-8")

@app.get("/logo.png")
def logo():
    return FileResponse(ROOT / "logo.png", media_type="image/png")

@app.get("/api/config")
def config():
    key, model = core.load_settings()
    return {"model": model, "configured": bool(key), "storage": "browser"}

@app.get("/api/watchlist")
def watchlist():
    return {"items": core.get_watchlist()}

@app.get("/api/quotes")
def watchlist_quotes(request: Request):
    symbols = request.query_params.get("symbols", "").split(",")
    return core.get_watchlist_quotes(force=request.query_params.get("refresh") == "1", tickers=symbols if symbols != [""] else None)

@app.get("/api/history")
def history():
    return {"messages": []}

@app.post("/api/chat/clear")
def clear_chat():
    return {"ok": True}

@app.get("/api/briefing")
def briefing(request: Request):
    return core.get_live_briefing(force=request.query_params.get("refresh") == "1")

@app.get("/api/research/status")
def research_status():
    return core.get_research_dataset_status()

@app.get("/api/research/history")
def research_history(symbol: str = "", limit: int = 3200):
    try:
        return core.get_daily_price_history(symbol.split(":")[-1], limit)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

@app.get("/api/overview")
def overview():
    try:
        return core.get_watchlist_monitoring()
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:300]}, status_code=502)

@app.get("/api/indices")
def indices(request: Request):
    return core.get_index_overview(force=request.query_params.get("refresh") == "1")

@app.get("/api/economic-calendar")
def economic_calendar(request: Request):
    payload = core.get_economic_calendar(force=request.query_params.get("refresh") == "1")
    payload["indicators"] = core.get_latest_macro_indicators(force=request.query_params.get("refresh") == "1")
    ticker = request.query_params.get("symbol", "").split(":")[-1].upper()
    payload["ticker_impact"] = core.macro_ticker_context(ticker, payload["indicators"].get("items", []))
    return payload

@app.get("/api/market")
def market(symbol: str = ""):
    try:
        return core.get_market_snapshot(symbol)
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:300]}, status_code=502)

@app.get("/api/trade-history")
def trade_history(symbol: str = ""):
    return {"ticker": symbol.split(":")[-1].upper(), "snapshots": []}

@app.post("/api/watchlist")
async def add_ticker(request: Request):
    try:
        data = await request.json()
        ticker = str(data.get("ticker", "")).strip().upper()
        name = str(data.get("name", ticker)).strip() or ticker
        if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,9}", ticker):
            raise ValueError("Ticker tidak valid.")
        item = {"s": core.market_symbol_for_ticker(ticker), "t": ticker, "n": name[:80], "q": "—", "c": "—", "up": True}
        return {"item": item}
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

@app.post("/api/chat")
async def chat(request: Request):
    try:
        data = await request.json()
        symbol = str(data.get("symbol", "NASDAQ:AAPL"))[:24]
        timeframe = str(data.get("timeframe", "1D"))[:12]
        messages = core.Handler.validate_chat(data.get("messages"))
        answer, model = await asyncio.to_thread(core.ask_chat, symbol, timeframe, messages, data.get("context"))
        latest_question = messages[-1]["content"] if messages else ""
        topic = core.detect_commodity_topic(latest_question)
        chart = None
        if topic and topic.get("symbol") == "CL=F" and any(term in latest_question.lower() for term in ("tahun", "year", "quartal", "kuartal", "q1", "q2", "proyeksi", "prediksi", "analisa", "analisis")):
            commodity = await asyncio.to_thread(core.get_commodity_snapshot, topic)
            chart = core.build_oil_quarter_chart(commodity)
        return {"reply": answer, "model": model, "chart": chart}
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:300]}, status_code=502)

@app.post("/api/analyze")
async def analyze(request: Request):
    try:
        data = await request.json()
        answer, model = core.ask_openrouter(str(data.get("symbol", "NASDAQ:AAPL"))[:24], str(data.get("timeframe", "1D"))[:12], str(data.get("context", ""))[:6000], str(data.get("pine", ""))[:12000])
        return {"analysis": answer, "model": model}
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:300]}, status_code=502)
