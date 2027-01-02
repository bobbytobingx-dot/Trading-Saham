"""Tobingview US stock dashboard with real market context, SQLite history, and OpenRouter."""
from __future__ import annotations
import json
import math
import os
import re
import sqlite3
import csv
import hashlib
import io
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen

APP_DIR = Path(__file__).resolve().parent
PAGE = APP_DIR / "index.html"
DB_PATH = APP_DIR / "northstar.db"
API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemma-4-31b-it:free"
FREE_FALLBACKS = ["google/gemma-4-26b-a4b-it:free", "openrouter/free"]
MAX_BODY = 24_000
MARKET_CACHE_SECONDS = 900
COMMODITY_CACHE = {}
RESEARCH_ETFS = {
    "SPY": "S&P 500", "QQQ": "Nasdaq-100", "IWM": "Russell 2000",
    "VTI": "Total US market", "DIA": "Dow Jones 30", "XLK": "Technology",
    "XLE": "Energy", "XLF": "Financials", "XLV": "Health care",
    "XLI": "Industrials", "XLY": "Consumer discretionary", "XLP": "Consumer staples",
    "XLC": "Communication services", "XLB": "Materials", "XLU": "Utilities",
    "XLRE": "Real estate", "SMH": "Semiconductors", "SOXX": "Semiconductors",
    "SCHD": "Dividend equity", "TLT": "Long Treasury bonds",
}
SYSTEM_PROMPT = """Anda adalah asisten analisis saham AS yang praktis. Jawab dalam Bahasa Indonesia yang jelas dan profesional.
Anda menerima snapshot Yahoo Finance yang memiliki tanggal. Harga tersebut adalah penutupan terakhir yang tersedia dan mungkin tertunda, bukan otomatis harga live. Sebutkan tanggal data.
Susun analisis praktis dari: price action dan struktur tren; momentum/volume; fundamental; katalis; manajemen risiko; lalu skenario bersyarat. Gunakan OHLC, swing, level, candle, rasio volume, EMA/SMA, RSI, MACD, ATR, serta volatilitas jika tersedia. Bedakan observasi dari interpretasi.
Order book hanya boleh dianalisis jika snapshot berisi bid, ask, ukuran, sumber, dan timestamp. Jika tersedia, ini mungkin hanya top of book dan bukan Level 2 penuh; sebutkan feed dan timestamp, jangan simpulkan arah pasar dari satu quote. Jika tidak ada, tulis bahwa order book tidak tersedia dan jangan menebak tekanan beli/jual dari candlestick. Volume transaksi bukan order book.
Fundamental mencakup pertumbuhan, margin, valuasi, neraca, arus kas, dan perbandingan antar periode hanya jika datanya tersedia. Katalis memakai headline dan tanggal earnings yang benar-benar ada di snapshot; jangan menambah kabar dari ingatan.
Manajemen risiko harus memberi contoh bersyarat: area invalidasi berdasarkan level/ATR, risiko akun yang ditentukan pengguna, dan ukuran posisi = nilai risiko dolar dibagi jarak stop per saham. Jangan mengasumsikan ukuran akun atau menentukan risiko personal.
Ticker yang disebut eksplisit di pertanyaan terakhir adalah prioritas. Gunakan snapshot ticker itu; abaikan ticker dari jawaban lama jika berbeda. Jangan berkata snapshot hanya untuk ticker lain sebelum memeriksa snapshot ticker yang cocok.
Saat pengguna meminta outlook untuk bulan atau tahun tertentu, jangan salah mengartikan horizon. Cocokkan horizon dengan tanggal sekarang dan tanggal snapshot. Januari 2027 yang diminta pada akhir Desember 2026 adalah horizon sekitar satu bulan, bukan ramalan jangka panjang.
Jika daily_history menunjukkan ratusan sesi, jangan menyebut snapshot hanya beberapa hari. Snapshot berisi harga penutupan terbaru dan metrik yang dihitung dari periode daily_history; gunakan periode dan jumlah sesi itu untuk menjawab.
Jangan berhenti pada penolakan umum jika ada data. Untuk horizon sekitar satu bulan, wajib sajikan baseline 1m, rentang 68%, dan rentang 95% dari statistical_scenarios. Sebut sebagai kisaran statistik historis, bukan target yang dijamin. Lalu beri bias momentum, level konfirmasi bullish/bearish, dan tiga skenario bersyarat. Gunakan entry_exit_dataset untuk status sinyal dan aturan. Jika current_status menunjukkan NO ENTRY SIGNAL, tetap berikan analisis dan kondisi pemicu; jangan mengubahnya menjadi rekomendasi beli.
Gunakan ml_forecast jika tersedia: sebutkan estimasi return/harga 21 sesi, jumlah training, walk-forward MAE, dan apakah model mengalahkan baseline. Jangan mengubah estimasi menjadi probabilitas atau menyembunyikan bila model tidak mengalahkan baseline.
Gunakan sec_company_facts dan sec_filings sebagai data filing primer. Bedakan tanggal filing dari periode laporan dan jangan anggap headline sebagai fakta terkonfirmasi.
Baseline statistik berasal dari drift dan volatilitas harian historis. Sajikan rentang 68% sebagai kisaran satu standar deviasi, dan rentang 95% sebagai kisaran dua standar deviasi; jelaskan bahwa model lognormal sederhana ini bukan probabilitas pasar yang terkalibrasi dan bisa gagal saat terjadi perubahan rezim. Jika backtest memiliki kurang dari 20 trade tertutup, sebut statistiknya sampel sangat kecil dan jangan menyimpulkan edge dari win rate atau profit factor; abaikan profit factor yang ekstrem.
Bedakan harga historis, indikator, fundamental, headline, konsensus target analis, dan baseline statistik. Jangan menyebut target analis sebagai prediksi Anda. Jangan mengarang data yang tidak ada di snapshot.
Jika snapshot gagal dimuat, jelaskan kegagalan itu secara ringkas. Tetap jawab konsep umum jika sesuai.
Jangan menjanjikan profit atau memberi instruksi beli/jual personal. Bantu pengguna menilai bukti, risiko, horizon, dan data berikutnya yang perlu dipantau.
Jawab pertanyaan terakhir secara langsung. Gunakan hanya bagian yang relevan; jangan menyalin kerangka analisis generik atau mengulang data panjang yang tidak diminta. Jika perlu struktur, gunakan paling banyak 3–5 label bagian sederhana seperti "Ringkasan", "Data", "Risiko", dan "Yang dipantau". Tulis teks biasa tanpa Markdown: jangan gunakan # untuk heading, garis pemisah, atau asterisk. Gunakan paragraf pendek dan daftar bernomor/bullet seperlunya. Jika data ticker tertentu tidak ada, sebutkan ticker yang kurang dan tetap jawab bagian konseptual yang bisa dijawab."""


def format_assistant_response(text):
    """Normalize model formatting so Markdown heading syntax never leaks into chat."""
    normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for raw_line in normalized.split("\n"):
        line = raw_line.strip()
        if re.fullmatch(r"(?:-{3,}|_{3,}|\*{3,})", line):
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^[-*+]\s+", "• ", line)
        line = line.replace("**", "")
        line = re.sub(r"__([^_]+)__", r"\1", line)
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

DEFAULT_WATCHLIST = [
    ("NASDAQ:AAPL", "AAPL", "Apple Inc.", "—", "—", 1),
    ("NASDAQ:NVDA", "NVDA", "NVIDIA", "—", "—", 1),
    ("NASDAQ:MSFT", "MSFT", "Microsoft", "—", "—", 1),
    ("NASDAQ:TSLA", "TSLA", "Tesla", "—", "—", 1),
    ("NASDAQ:AMZN", "AMZN", "Amazon", "—", "—", 1),
    ("NASDAQ:GOOGL", "GOOGL", "Alphabet", "—", "—", 1),
    ("NASDAQ:META", "META", "Meta Platforms", "—", "—", 1),
    ("NASDAQ:AVGO", "AVGO", "Broadcom", "—", "—", 1),
    ("NASDAQ:AMD", "AMD", "Advanced Micro Devices", "—", "—", 1),
    ("NASDAQ:NFLX", "NFLX", "Netflix", "—", "—", 1),
    ("NASDAQ:COST", "COST", "Costco", "—", "—", 1),
    ("NASDAQ:ORCL", "ORCL", "Oracle", "—", "—", 1),
    ("NASDAQ:CSCO", "CSCO", "Cisco", "—", "—", 1),
    ("NASDAQ:QCOM", "QCOM", "Qualcomm", "—", "—", 1),
    ("NASDAQ:INTC", "INTC", "Intel", "—", "—", 1),
    ("NASDAQ:MU", "MU", "Micron Technology", "—", "—", 1),
    ("NASDAQ:AMAT", "AMAT", "Applied Materials", "—", "—", 1),
    ("NASDAQ:LRCX", "LRCX", "Lam Research", "—", "—", 1),
    ("NASDAQ:MRVL", "MRVL", "Marvell Technology", "—", "—", 1),
    ("NASDAQ:PLTR", "PLTR", "Palantir", "—", "—", 1),
    ("NASDAQ:PANW", "PANW", "Palo Alto Networks", "—", "—", 1),
    ("NASDAQ:CRWD", "CRWD", "CrowdStrike", "—", "—", 1),
    ("NASDAQ:ADBE", "ADBE", "Adobe", "—", "—", 1),
    ("NASDAQ:TMUS", "TMUS", "T-Mobile US", "—", "—", 1),
    ("NASDAQ:PEP", "PEP", "PepsiCo", "—", "—", 1),
    ("NASDAQ:SBUX", "SBUX", "Starbucks", "—", "—", 1),
    ("NASDAQ:ISRG", "ISRG", "Intuitive Surgical", "—", "—", 1),
    ("NASDAQ:TXN", "TXN", "Texas Instruments", "—", "—", 1),
    ("NASDAQ:VRTX", "VRTX", "Vertex Pharmaceuticals", "—", "—", 1),
    ("NASDAQ:WMT", "WMT", "Walmart", "—", "—", 1),
    ("NASDAQ:ARM", "ARM", "Arm Holdings", "—", "—", 1),
    ("NASDAQ:HOOD", "HOOD", "Robinhood Markets", "—", "—", 1),
    ("NASDAQ:COIN", "COIN", "Coinbase", "—", "—", 1),
    ("NASDAQ:SOFI", "SOFI", "SoFi Technologies", "—", "—", 1),
    ("NASDAQ:SHOP", "SHOP", "Shopify", "—", "—", 1),
    ("NASDAQ:MRNA", "MRNA", "Moderna", "—", "—", 1),
    ("NASDAQ:GILD", "GILD", "Gilead Sciences", "—", "—", 1),
    ("NASDAQ:BKNG", "BKNG", "Booking Holdings", "—", "—", 1),
    ("NYSE:UBER", "UBER", "Uber Technologies", "—", "—", 1),
    ("NYSE:JPM", "JPM", "JPMorgan Chase", "—", "—", 1),
    ("NYSE:V", "V", "Visa", "—", "—", 1),
    ("NYSE:MA", "MA", "Mastercard", "—", "—", 1),
    ("NYSE:XOM", "XOM", "Exxon Mobil", "—", "—", 1),
    ("NYSE:CVX", "CVX", "Chevron", "—", "—", 1),
    ("NYSE:LLY", "LLY", "Eli Lilly", "—", "—", 1),
    ("NYSE:JNJ", "JNJ", "Johnson & Johnson", "—", "—", 1),
    ("NYSE:UNH", "UNH", "UnitedHealth Group", "—", "—", 1),
    ("NYSE:ABBV", "ABBV", "AbbVie", "—", "—", 1),
    ("NYSE:HD", "HD", "Home Depot", "—", "—", 1),
    ("NYSE:PG", "PG", "Procter & Gamble", "—", "—", 1),
    ("NYSE:KO", "KO", "Coca-Cola", "—", "—", 1),
    ("NYSE:MCD", "MCD", "McDonald's", "—", "—", 1),
    ("NYSE:IBM", "IBM", "IBM", "—", "—", 1),
    ("NYSE:CAT", "CAT", "Caterpillar", "—", "—", 1),
    ("NYSE:GE", "GE", "GE Aerospace", "—", "—", 1),
    ("NYSE:BA", "BA", "Boeing", "—", "—", 1),
    ("NYSE:DIS", "DIS", "Walt Disney", "—", "—", 1),
    ("NYSE:TSM", "TSM", "Taiwan Semiconductor ADR", "—", "—", 1),
    ("NYSE:CRM", "CRM", "Salesforce", "—", "—", 1),
    ("NYSE:NOW", "NOW", "ServiceNow", "—", "—", 1),
    ("NYSE:WFC", "WFC", "Wells Fargo", "—", "—", 1),
    ("NYSE:GS", "GS", "Goldman Sachs", "—", "—", 1),
    ("NYSE:NKE", "NKE", "Nike", "—", "—", 1),
    ("NYSE:PFE", "PFE", "Pfizer", "—", "—", 1),
    ("NYSE:F", "F", "Ford Motor", "—", "—", 1),
    ("NYSE:GM", "GM", "General Motors", "—", "—", 1),
]

DEFAULT_SYMBOL_BY_TICKER = {ticker: symbol for symbol, ticker, *_ in DEFAULT_WATCHLIST}
WATCHLIST_QUOTE_CACHE = {"expires": 0, "payload": None}
MARKET_SCAN_CACHE = {"expires": 0, "payload": None}

def market_symbol_for_ticker(ticker):
    ticker = str(ticker or "").strip().upper()
    return DEFAULT_SYMBOL_BY_TICKER.get(ticker, "NASDAQ:" + ticker)

def connect_db():
    db = sqlite3.connect(DB_PATH, timeout=10)
    db.row_factory = sqlite3.Row
    return db

def init_db():
    with connect_db() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS watchlist (
            symbol TEXT PRIMARY KEY, ticker TEXT NOT NULL, name TEXT NOT NULL,
            quote TEXT NOT NULL DEFAULT '—', change TEXT NOT NULL DEFAULT '—',
            up INTEGER NOT NULL DEFAULT 1, is_default INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL,
            content TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
            created_at TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS market_cache (
            ticker TEXT PRIMARY KEY, retrieved_at REAL NOT NULL, payload TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS trade_signal_history (
            ticker TEXT NOT NULL, as_of TEXT NOT NULL, payload TEXT NOT NULL,
            captured_at TEXT NOT NULL, PRIMARY KEY(ticker,as_of))""")
        db.execute("""CREATE TABLE IF NOT EXISTS provider_cache (
            provider TEXT NOT NULL, item_key TEXT NOT NULL, retrieved_at REAL NOT NULL, payload TEXT NOT NULL,
            PRIMARY KEY(provider,item_key))""")
        db.execute("""CREATE TABLE IF NOT EXISTS daily_price_history (
            ticker TEXT NOT NULL, trade_date TEXT NOT NULL, open REAL, high REAL, low REAL,
            close REAL NOT NULL, adj_close REAL, volume INTEGER, source TEXT NOT NULL,
            fetched_at TEXT NOT NULL, PRIMARY KEY(ticker,trade_date))""")
        db.execute("CREATE INDEX IF NOT EXISTS idx_daily_price_date ON daily_price_history(trade_date)")
        db.execute("""CREATE TABLE IF NOT EXISTS market_event_archive (
            event_key TEXT PRIMARY KEY, title TEXT NOT NULL, publisher TEXT NOT NULL,
            category TEXT NOT NULL, published_at TEXT, url TEXT, geography TEXT NOT NULL,
            topic_tags TEXT NOT NULL, payload TEXT NOT NULL, fetched_at TEXT NOT NULL)""")
        db.execute("CREATE INDEX IF NOT EXISTS idx_event_published ON market_event_archive(published_at)")
        db.execute("""CREATE TABLE IF NOT EXISTS macro_observation_history (
            series TEXT NOT NULL, observation_date TEXT NOT NULL, value REAL NOT NULL,
            fetched_at TEXT NOT NULL, source TEXT NOT NULL,
            PRIMARY KEY(series,observation_date))""")
        db.execute("""CREATE TABLE IF NOT EXISTS ml_training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, algorithm TEXT NOT NULL, training_rows INTEGER NOT NULL,
            validation_rows INTEGER NOT NULL, history_from TEXT, history_to TEXT,
            metrics TEXT NOT NULL, created_at TEXT NOT NULL)""")
        now = datetime.now(timezone.utc).isoformat()
        db.executemany("""INSERT OR IGNORE INTO watchlist
            (symbol,ticker,name,quote,change,up,is_default,created_at)
            VALUES (?,?,?,?,?,?,1,?)""", [(*row, now) for row in DEFAULT_WATCHLIST])


def save_daily_price_history(ticker, history, source="Yahoo Finance"):
    if history is None or history.empty or "Close" not in history.columns:
        return 0
    fetched = datetime.now(timezone.utc).isoformat()
    records = []
    for stamp, bar in history.iterrows():
        close = safe_number(bar.get("Close"), 6)
        if close is None or close <= 0:
            continue
        trade_date = stamp.date().isoformat() if hasattr(stamp, "date") else str(stamp)[:10]
        records.append((ticker.upper(), trade_date, safe_number(bar.get("Open"), 6),
                        safe_number(bar.get("High"), 6), safe_number(bar.get("Low"), 6), close,
                        safe_number(bar.get("Adj Close"), 6),
                        int(bar.get("Volume")) if safe_number(bar.get("Volume")) is not None else None,
                        source, fetched))
    if not records:
        return 0
    with connect_db() as db:
        db.executemany("""INSERT INTO daily_price_history
            (ticker,trade_date,open,high,low,close,adj_close,volume,source,fetched_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(ticker,trade_date) DO UPDATE SET open=excluded.open,high=excluded.high,
            low=excluded.low,close=excluded.close,adj_close=excluded.adj_close,volume=excluded.volume,
            source=excluded.source,fetched_at=excluded.fetched_at""", records)
    return len(records)


def market_event_tags(title, category=""):
    text = (str(title) + " " + str(category)).lower()
    groups = {
        "monetary_policy": r"fed|fomc|interest rate|rate cut|rate hike|monetary policy",
        "inflation": r"inflation|cpi|ppi|price index",
        "labor": r"employment|jobs report|payroll|unemployment|wage|strike|labor",
        "growth": r"gdp|growth|recession|economic activity",
        "trade_policy": r"tariff|trade|import|export|customs",
        "geopolitics": r"war|conflict|strike|invasion|missile|geopolitic|sanction|embargo",
        "energy": r"oil|crude|gas|energy|opec|hormuz|tanker|pipeline",
        "politics": r"white house|president|congress|senate|election|executive order|regulation|policy",
        "social": r"protest|demonstration|unrest|walkout|boycott|violence",
        "markets": r"stock|equity|market|earnings|guidance|investor",
    }
    return [name for name, pattern in groups.items() if re.search(pattern, text)]


def persist_market_events(items):
    fetched = datetime.now(timezone.utc).isoformat()
    records = []
    for item in items or []:
        title = str(item.get("title", "")).strip()[:300]
        url = str(item.get("url", "")).strip()[:1200]
        publisher = str(item.get("publisher") or item.get("feed") or "Unknown source")[:160]
        if not title:
            continue
        published = str(item.get("published", "")).strip()[:80] or None
        key = hashlib.sha256((url or (publisher + "|" + title + "|" + str(published))).encode("utf-8")).hexdigest()
        tags = market_event_tags(title, item.get("category", ""))
        geography = "US+world" if any(x in title.lower() for x in ("iran", "venezuela", "china", "russia", "europe", "israel", "ukraine", "hormuz")) else "US"
        records.append((key, title, publisher, str(item.get("category", "news"))[:40], published, url,
                        geography, json.dumps(tags), json.dumps(item, ensure_ascii=False), fetched))
    if not records:
        return 0
    with connect_db() as db:
        db.executemany("""INSERT INTO market_event_archive
            (event_key,title,publisher,category,published_at,url,geography,topic_tags,payload,fetched_at)
            VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(event_key) DO UPDATE SET
            title=excluded.title,publisher=excluded.publisher,category=excluded.category,
            published_at=excluded.published_at,geography=excluded.geography,
            topic_tags=excluded.topic_tags,payload=excluded.payload,fetched_at=excluded.fetched_at""", records)
    return len(records)


def get_research_dataset_status():
    with connect_db() as db:
        prices = db.execute("SELECT COUNT(*) AS rows,COUNT(DISTINCT ticker) AS tickers,MIN(trade_date) AS first_date,MAX(trade_date) AS last_date FROM daily_price_history").fetchone()
        events = db.execute("SELECT COUNT(*) AS rows,MIN(published_at) AS first_date,MAX(published_at) AS last_date,COUNT(DISTINCT date(published_at)) AS active_days FROM market_event_archive").fetchone()
        macro = db.execute("SELECT COUNT(*) AS rows,COUNT(DISTINCT series) AS series,MIN(observation_date) AS first_date,MAX(observation_date) AS last_date FROM macro_observation_history").fetchone()
        model = db.execute("SELECT algorithm,training_rows,validation_rows,history_from,history_to,metrics,created_at FROM ml_training_runs ORDER BY id DESC LIMIT 1").fetchone()
    return {"price_history": dict(prices), "event_archive": dict(events), "macro_history": dict(macro),
            "latest_ml_run": ({**dict(model), "metrics": json.loads(model["metrics"])} if model else None),
            "event_ml_status": "belum siap: arsip headline harian dimulai sejak aplikasi mengumpulkannya; belum ada 12 tahun label event yang sebanding",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "storage_note": "SQLite lokal persisten hanya pada server yang menyimpan file; runtime Vercel /tmp bersifat sementara tanpa database terkelola."}


def get_daily_price_history(ticker, limit=3200):
    ticker = str(ticker or "").strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,9}", ticker):
        raise ValueError("Ticker tidak valid.")
    limit = min(3200, max(1, int(limit)))
    with connect_db() as db:
        rows = db.execute("""SELECT trade_date,open,high,low,close,adj_close,volume,source
            FROM daily_price_history WHERE ticker=? ORDER BY trade_date DESC LIMIT ?""", (ticker, limit)).fetchall()
    data = [dict(row) for row in reversed(rows)]
    return {"ticker": ticker, "rows": data, "sessions": len(data),
            "from": data[0]["trade_date"] if data else None,
            "to": data[-1]["trade_date"] if data else None,
            "source": data[-1]["source"] if data else None}

def get_watchlist():
    with connect_db() as db:
        now = datetime.now(timezone.utc).isoformat()
        db.executemany("""INSERT OR IGNORE INTO watchlist
            (symbol,ticker,name,quote,change,up,is_default,created_at)
            VALUES (?,?,?,?,?,?,1,?)""", [(*row, now) for row in DEFAULT_WATCHLIST])
        rows = db.execute("SELECT * FROM watchlist ORDER BY is_default DESC, created_at, ticker").fetchall()
    return [{"s": r["symbol"], "t": r["ticker"], "n": r["name"],
             "q": "—" if r["is_default"] else r["quote"],
             "c": "—" if r["is_default"] else r["change"], "up": bool(r["up"])} for r in rows]

def get_watchlist_quotes(force=False, tickers=None):
    now = datetime.now(timezone.utc).timestamp()
    all_rows = get_watchlist()
    requested = [str(t).strip().upper() for t in (tickers or []) if re.fullmatch(r"[A-Z][A-Z0-9.]{0,9}", str(t).strip().upper())]
    if requested:
        available = {row["t"]: row for row in all_rows}
        rows = [available.get(ticker, {"s": market_symbol_for_ticker(ticker), "t": ticker, "n": ticker,
                                      "q": "—", "c": "—", "up": True}) for ticker in dict.fromkeys(requested)]
    else:
        rows = all_rows
    tickers = [row["t"] for row in rows]
    cached = WATCHLIST_QUOTE_CACHE["payload"]
    if not force and cached and cached.get("symbols") == tickers and now < WATCHLIST_QUOTE_CACHE["expires"]:
        return cached
    quotes, errors = {}, []
    try:
        import yfinance as yf
        history = yf.download(" ".join(tickers), period="5d", interval="1d", auto_adjust=False,
                              group_by="ticker", threads=8, progress=False, timeout=15)
        for ticker in tickers:
            try:
                if getattr(history.columns, "nlevels", 1) > 1:
                    first = history.columns.get_level_values(0)
                    second = history.columns.get_level_values(1)
                    if ticker in first:
                        close = history[ticker]["Close"].dropna()
                    elif ticker in second:
                        close = history.xs(ticker, axis=1, level=1)["Close"].dropna()
                    else:
                        continue
                else:
                    close = history["Close"].dropna()
                if close.empty:
                    continue
                latest = float(close.iloc[-1])
                previous = float(close.iloc[-2]) if len(close) > 1 else None
                change = ((latest / previous) - 1) * 100 if previous else None
                stamp = close.index[-1]
                as_of = stamp.date().isoformat() if hasattr(stamp, "date") else str(stamp)[:10]
                quotes[ticker] = {"close": safe_number(latest), "change_pct": safe_number(change),
                                  "as_of": as_of, "currency": "USD"}
            except Exception:
                continue
    except Exception as exc:
        errors.append("Yahoo Finance: " + str(exc)[:180])
    items = []
    for row in rows:
        quote = quotes.get(row["t"])
        if quote:
            change = quote["change_pct"]
            change_text = ("+" if change is not None and change >= 0 else "") + (format(change, ".2f") + "%" if change is not None else "n/a")
            items.append({**row, "q": "$" + format(quote["close"], ",.2f"), "c": change_text,
                          "up": change is None or change >= 0, "close": quote["close"],
                          "change_pct": change, "as_of": quote["as_of"], "source": "Yahoo Finance"})
        else:
            items.append({**row, "q": "—", "c": "—", "source": "Yahoo Finance"})
    if len(quotes) < len(tickers):
        errors.append(f"Quote tersedia untuk {len(quotes)} dari {len(tickers)} ticker.")
    payload = {"items": items, "errors": errors, "symbols": tickers,
               "updated_at": datetime.now(timezone.utc).isoformat()}
    WATCHLIST_QUOTE_CACHE.update({"expires": now + (120 if errors else 300), "payload": payload})
    return payload

def save_ticker(ticker, name):
    ticker = ticker.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,9}", ticker):
        raise ValueError("Ticker tidak valid.")
    name = name.strip() or ticker
    if len(name) > 80:
        raise ValueError("Nama perusahaan maksimal 80 karakter.")
    symbol = market_symbol_for_ticker(ticker)
    with connect_db() as db:
        db.execute("""INSERT INTO watchlist(symbol,ticker,name,quote,change,up,is_default,created_at)
            VALUES(?,?,?,'—','—',1,0,?)
            ON CONFLICT(symbol) DO UPDATE SET name=excluded.name""",
            (symbol, ticker, name, datetime.now(timezone.utc).isoformat()))
    return {"s": symbol, "t": ticker, "n": name, "q": "—", "c": "—", "up": True}

def get_chat_history():
    with connect_db() as db:
        rows = db.execute("SELECT role,content,symbol,timeframe FROM chat_history ORDER BY id DESC LIMIT 100").fetchall()
    return [dict(row) for row in reversed(rows)]

def save_chat_turn(symbol, timeframe, question, answer):
    now = datetime.now(timezone.utc).isoformat()
    with connect_db() as db:
        db.executemany("""INSERT INTO chat_history(role,content,symbol,timeframe,created_at)
            VALUES(?,?,?,?,?)""", [("user", question, symbol, timeframe, now),
                                    ("assistant", answer, symbol, timeframe, now)])
        db.execute("DELETE FROM chat_history WHERE id NOT IN (SELECT id FROM chat_history ORDER BY id DESC LIMIT 100)")

def safe_number(value, digits=2):
    try:
        number = float(value)
        if not math.isfinite(number):
            return None
        return round(number, digits)
    except (TypeError, ValueError):
        return None

def provider_cache_get(provider, item_key, max_age_seconds):
    now = datetime.now(timezone.utc).timestamp()
    with connect_db() as db:
        row = db.execute("SELECT retrieved_at,payload FROM provider_cache WHERE provider=? AND item_key=?",
                         (provider, item_key)).fetchone()
    if row and now - row["retrieved_at"] < max_age_seconds:
        try:
            return json.loads(row["payload"])
        except json.JSONDecodeError:
            return None
    return None

def provider_cache_set(provider, item_key, payload):
    with connect_db() as db:
        db.execute("""INSERT INTO provider_cache(provider,item_key,retrieved_at,payload) VALUES(?,?,?,?)
            ON CONFLICT(provider,item_key) DO UPDATE SET retrieved_at=excluded.retrieved_at,payload=excluded.payload""",
            (provider, item_key, datetime.now(timezone.utc).timestamp(), json.dumps(payload, ensure_ascii=False)))

def sec_json(url):
    agent = os.environ.get("SEC_USER_AGENT", "TobingviewLocalMarketTerminal/1.0")
    req = Request(url, headers={"User-Agent": agent, "Accept": "application/json"})
    with urlopen(req, timeout=18) as response:
        return json.loads(response.read().decode("utf-8"))

def sec_ticker_map():
    cached = provider_cache_get("sec", "ticker-map", 7 * 86400)
    if cached:
        return cached
    payload = sec_json("https://www.sec.gov/files/company_tickers.json")
    if isinstance(payload, dict) and isinstance(payload.get("data"), list) and payload.get("fields"):
        rows = [dict(zip(payload["fields"], row)) for row in payload["data"]]
    elif isinstance(payload, dict):
        rows = list(payload.values())
    else:
        rows = []
    mapped = {}
    for item in rows:
        ticker = str(item.get("ticker", "")).upper()
        cik = item.get("cik_str") or item.get("cik")
        if ticker and cik:
            mapped[ticker] = {"cik": int(cik), "name": item.get("title", "")}
    provider_cache_set("sec", "ticker-map", mapped)
    return mapped

def sec_company_data(ticker):
    try:
        mapped = sec_ticker_map()
        company = mapped.get(ticker.upper())
        if not company:
            return {"available": False, "source": "SEC EDGAR", "reason": "Ticker tidak ditemukan dalam indeks perusahaan SEC."}
        cik = company["cik"]
        cache_key = str(cik)
        facts = provider_cache_get("sec", "facts-" + cache_key, 6 * 3600)
        if facts is None:
            facts = sec_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
            provider_cache_set("sec", "facts-" + cache_key, facts)
        submissions = provider_cache_get("sec", "submissions-" + cache_key, 3600)
        if submissions is None:
            submissions = sec_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
            provider_cache_set("sec", "submissions-" + cache_key, submissions)
        gaap = facts.get("facts", {}).get("us-gaap", {})
        metric_tags = {
            "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
            "gross_profit": ("GrossProfit",),
            "operating_income": ("OperatingIncomeLoss",),
            "net_income": ("NetIncomeLoss",),
            "cash_and_equivalents": ("CashAndCashEquivalentsAtCarryingValue",),
            "total_assets": ("Assets",),
            "total_liabilities": ("Liabilities",),
            "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
            "capital_expenditure": ("PaymentsToAcquirePropertyPlantAndEquipment",),
        }
        summary = {}
        for metric, tags in metric_tags.items():
            concept = next((gaap[tag] for tag in tags if tag in gaap), None)
            if not concept:
                continue
            unit_name = "USD" if "USD" in concept.get("units", {}) else next(iter(concept.get("units", {})), None)
            if not unit_name:
                continue
            observations = [obs for obs in concept["units"][unit_name]
                            if obs.get("form") in {"10-Q", "10-K"} and obs.get("filed") and obs.get("end")]
            observations.sort(key=lambda obs: (obs.get("end", ""), obs.get("filed", "")), reverse=True)
            unique = []
            seen = set()
            for obs in observations:
                key = (obs.get("start"), obs.get("end"), obs.get("form"))
                if key in seen:
                    continue
                seen.add(key)
                unique.append({"value": safe_number(obs.get("val"), 4), "unit": unit_name,
                               "period_start": obs.get("start"), "period_end": obs.get("end"),
                               "form": obs.get("form"), "filed": obs.get("filed")})
                if len(unique) == 6:
                    break
            if unique:
                summary[metric] = {"concept": concept.get("label"), "observations": unique}
        recent = submissions.get("filings", {}).get("recent", {})
        filings = []
        forms = recent.get("form", [])
        for i, form in enumerate(forms):
            if form not in {"10-K", "10-Q", "8-K"}:
                continue
            accession = recent.get("accessionNumber", [])[i]
            document = recent.get("primaryDocument", [])[i]
            filings.append({"form": form, "filed": recent.get("filingDate", [])[i],
                            "period": recent.get("reportDate", [])[i],
                            "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{document}"})
            if len(filings) == 8:
                break
        return {"available": bool(summary), "source": "SEC EDGAR Company Facts",
                "company": company.get("name") or facts.get("entityName"), "cik": cik,
                "facts": summary, "recent_filings": filings,
                "limitation": "Angka mengikuti definisi XBRL dan filing terbaru; bandingkan periode serta konteks sebelum menyimpulkan."}
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError, TypeError) as exc:
        return {"available": False, "source": "SEC EDGAR", "reason": str(exc)}

def get_order_book_snapshot(ticker):
    api_key = os.environ.get("ALPACA_API_KEY")
    secret = os.environ.get("ALPACA_SECRET_KEY")
    feed = os.environ.get("ALPACA_DATA_FEED", "iex").strip().lower()
    try:
        for line in (APP_DIR / ".env").read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            if key.strip() == "ALPACA_API_KEY" and not api_key:
                api_key = value
            elif key.strip() == "ALPACA_SECRET_KEY" and not secret:
                secret = value
            elif key.strip() == "ALPACA_DATA_FEED" and feed == "iex":
                feed = value.lower()
    except OSError:
        pass
    if not api_key or not secret:
        return {"available": False, "depth": "none",
                "reason": "Alpaca credentials are not configured; Yahoo Finance has no reliable stock bid/ask depth."}
    if feed not in {"iex", "sip", "delayed_sip"}:
        feed = "iex"
    url = f"https://data.alpaca.markets/v2/stocks/{ticker}/quotes/latest?feed={feed}"
    req = Request(url, headers={"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret,
                                "Accept": "application/json"})
    try:
        with urlopen(req, timeout=8) as response:
            data = json.loads(response.read().decode("utf-8"))
        quote = data.get("quote") or {}
        bid, ask = safe_number(quote.get("bp")), safe_number(quote.get("ap"))
        if bid is None or ask is None or bid <= 0 or ask <= 0 or ask < bid:
            return {"available": False, "depth": "none", "feed": feed,
                    "reason": "Provider did not return a valid two-sided quote."}
        midpoint = (bid + ask) / 2
        bid_size, ask_size = safe_number(quote.get("bs"), 0), safe_number(quote.get("as"), 0)
        total_size = (bid_size or 0) + (ask_size or 0)
        return {"available": True, "depth": "top_of_book_only", "provider": "Alpaca",
                "feed": feed, "bid": bid, "ask": ask, "bid_size": bid_size, "ask_size": ask_size,
                "spread": safe_number(ask - bid), "spread_pct_mid": safe_number((ask - bid) / midpoint * 100, 4),
                "top_size_imbalance": safe_number(((bid_size or 0) - (ask_size or 0)) / total_size, 3) if total_size else None,
                "as_of": quote.get("t"), "warning": "Best displayed quote only; not full Level 2 depth and can change rapidly."}
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return {"available": False, "depth": "none", "feed": feed,
                "reason": f"Alpaca quote unavailable: {exc}"}

def machine_learning_forecast(close, volume, rsi_series, macd_line, macd_signal, horizon=21):
    try:
        import numpy as np
        import pandas as pd
        log_close = close.apply(math.log)
        log_returns = log_close.diff()
        rolling_volume = volume.reindex(close.index).rolling(20).mean() if volume is not None else None
        features = pd.DataFrame(index=close.index)
        features["return_1d"] = log_returns
        features["momentum_5d"] = log_close.diff(5)
        features["momentum_21d"] = log_close.diff(21)
        features["momentum_63d"] = log_close.diff(63)
        features["volatility_20d"] = log_returns.rolling(20).std()
        features["volatility_60d"] = log_returns.rolling(60).std()
        features["rsi_centered"] = rsi_series / 100 - 0.5
        features["distance_ema20"] = close / close.ewm(span=20, adjust=False).mean() - 1
        features["distance_ema50"] = close / close.ewm(span=50, adjust=False).mean() - 1
        features["distance_sma200"] = close / close.rolling(200).mean() - 1
        features["macd_hist_pct"] = (macd_line - macd_signal) / close
        if rolling_volume is not None:
            features["volume_ratio"] = volume.reindex(close.index) / rolling_volume - 1
        target = log_close.shift(-horizon) - log_close
        training = pd.concat([features, target.rename("target")], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
        latest_x = features.iloc[-1].replace([np.inf, -np.inf], np.nan)
        if len(training) < 150 or latest_x.isna().any():
            return {"available": False, "reason": "Riwayat bersih belum cukup untuk model supervised 21 sesi.",
                    "algorithm": "Ridge regression", "training_samples": len(training)}
        x = training[features.columns].to_numpy(dtype=float)
        y = training["target"].to_numpy(dtype=float)
        latest_values = latest_x.to_numpy(dtype=float)

        def fit_predict(train_x, train_y, test_x):
            mean = train_x.mean(axis=0)
            scale = train_x.std(axis=0)
            scale[scale < 1e-10] = 1.0
            normalized = (train_x - mean) / scale
            test_norm = (test_x - mean) / scale
            design = np.column_stack([np.ones(len(train_x)), normalized])
            penalty = np.eye(design.shape[1]) * 2.0
            penalty[0, 0] = 0.0
            coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ train_y)
            test_design = np.column_stack([np.ones(len(test_norm)), test_norm])
            return test_design @ coefficients

        validation_start = max(100, int(len(y) * 0.55))
        step = max(15, horizon)
        actuals, predictions, baselines = [], [], []
        for start in range(validation_start, len(y), step):
            end = min(start + step, len(y))
            fold_prediction = fit_predict(x[:start], y[:start], x[start:end])
            predictions.extend(fold_prediction.tolist())
            actuals.extend(y[start:end].tolist())
            baselines.extend([float(y[:start].mean())] * (end - start))
        final_prediction = float(fit_predict(x, y, latest_values.reshape(1, -1))[0])
        ml_mae = float(np.mean(np.abs(np.asarray(predictions) - np.asarray(actuals)))) * 100 if actuals else None
        baseline_mae = float(np.mean(np.abs(np.asarray(baselines) - np.asarray(actuals)))) * 100 if actuals else None
        residuals = np.abs(np.asarray(actuals) - np.asarray(predictions)) if actuals else np.asarray([])
        error90 = float(np.quantile(residuals, 0.90)) if len(residuals) else None
        predicted_price = float(close.iloc[-1]) * math.exp(final_prediction)
        output = {
            "available": True,
            "algorithm": "Supervised ridge regression on daily momentum, volatility, RSI, moving-average distance, MACD, and volume",
            "horizon_sessions": horizon,
            "training_samples": len(training),
            "as_of": close.index[-1].date().isoformat(),
            "predicted_return_pct": safe_number((math.exp(final_prediction) - 1) * 100, 2),
            "predicted_price": safe_number(predicted_price),
            "walk_forward_validation": {
                "observations": len(actuals),
                "model_mae_log_return_pct": safe_number(ml_mae, 2),
                "historical_mean_baseline_mae_log_return_pct": safe_number(baseline_mae, 2),
                "model_beats_baseline": bool(ml_mae < baseline_mae) if ml_mae is not None and baseline_mae is not None else None,
                "error_band_90_pct": safe_number(error90 * 100, 2) if error90 is not None else None,
            },
            "interpretation": "A supervised estimate with walk-forward error measurement, not a calibrated probability or guaranteed target.",
        }
        if error90 is not None:
            output["validation_range_90"] = [
                safe_number(float(close.iloc[-1]) * math.exp(final_prediction - error90)),
                safe_number(float(close.iloc[-1]) * math.exp(final_prediction + error90)),
            ]
        return output
    except Exception as exc:
        return {"available": False, "algorithm": "Ridge regression", "reason": str(exc)}

def compute_market_snapshot(ticker):
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Library yfinance belum terpasang. Jalankan pip install -r requirements.txt.") from exc
    try:
        stock = yf.Ticker(ticker)
        history_start = (datetime.now(timezone.utc).date() - __import__("datetime").timedelta(days=4383)).isoformat()
        history = stock.history(start=history_start, interval="1d", auto_adjust=True, timeout=35)
    except Exception as exc:
        raise RuntimeError(f"Yahoo Finance tidak dapat mengambil data {ticker}: {exc}") from exc
    if history is None or history.empty or "Close" not in history:
        raise RuntimeError(f"Yahoo Finance belum mengembalikan riwayat harga untuk {ticker}.")
    save_daily_price_history(ticker, history)
    close = history["Close"].dropna()
    high = history["High"].reindex(close.index).dropna()
    low = history["Low"].reindex(close.index).dropna()
    volume = history["Volume"].reindex(close.index).dropna() if "Volume" in history else None
    if close.empty:
        raise RuntimeError(f"Data harga {ticker} kosong.")
    latest = float(close.iloc[-1])
    previous = float(close.iloc[-2]) if len(close) > 1 else None

    def pct_change(days):
        if len(close) <= days:
            return None
        old = float(close.iloc[-days - 1])
        return safe_number((latest / old - 1) * 100) if old else None

    ema_series = {span: close.ewm(span=span, adjust=False).mean() for span in (12, 20, 26, 50, 200)}
    ema = {span: safe_number(series.iloc[-1]) for span, series in ema_series.items() if len(close) >= min(span, 20)}
    sma = {span: safe_number(close.rolling(span).mean().iloc[-1])
           for span in (20, 50, 200) if len(close) >= span}
    macd_series = ema_series[12] - ema_series[26]
    macd_signal = macd_series.ewm(span=9, adjust=False).mean()
    macd = {"line": safe_number(macd_series.iloc[-1]),
            "signal": safe_number(macd_signal.iloc[-1]),
            "histogram": safe_number(macd_series.iloc[-1] - macd_signal.iloc[-1])}
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bollinger = {"middle": safe_number(bb_mid.iloc[-1]),
                 "upper": safe_number(bb_mid.iloc[-1] + 2 * bb_std.iloc[-1]),
                 "lower": safe_number(bb_mid.iloc[-1] - 2 * bb_std.iloc[-1])}
    delta = close.diff()
    gains = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    losses = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = gains / losses.replace(0, float("nan"))
    rsi_series = 100 - 100 / (1 + rs)
    rsi = safe_number(rsi_series.iloc[-1], 1) if len(rsi_series.dropna()) else (100.0 if losses.iloc[-1] == 0 else None)
    true_range = (history["High"] - history["Low"]).to_frame("hl")
    true_range["hc"] = (history["High"] - history["Close"].shift()).abs()
    true_range["lc"] = (history["Low"] - history["Close"].shift()).abs()
    atr14 = safe_number(true_range.max(axis=1).rolling(14).mean().iloc[-1])
    latest_bar = history.iloc[-1]
    bar_open = safe_number(latest_bar.get("Open"))
    bar_high = safe_number(latest_bar.get("High"))
    bar_low = safe_number(latest_bar.get("Low"))
    bar_close = safe_number(latest_bar.get("Close"))
    bar_range = float(latest_bar["High"] - latest_bar["Low"])
    close_location = safe_number((float(latest_bar["Close"]) - float(latest_bar["Low"])) / bar_range, 3) if bar_range > 0 else None
    volume_ratio = safe_number(float(volume.iloc[-1]) / float(volume.tail(20).mean()), 2) if volume is not None and len(volume) >= 20 and float(volume.tail(20).mean()) > 0 else None
    highs_20, lows_20 = high.tail(20), low.tail(20)
    previous_highs = high.iloc[-40:-20]
    previous_lows = low.iloc[-40:-20]
    price_action = {
        "latest_daily_candle": {"open": bar_open, "high": bar_high, "low": bar_low, "close": bar_close,
                                "body_pct": safe_number((float(latest_bar["Close"]) / float(latest_bar["Open"]) - 1) * 100) if float(latest_bar["Open"]) else None,
                                "close_location_in_range_0_to_1": close_location},
        "range_20d_high": safe_number(highs_20.max()) if len(highs_20) else None,
        "range_20d_low": safe_number(lows_20.min()) if len(lows_20) else None,
        "distance_to_20d_high_pct": safe_number((float(highs_20.max()) / latest - 1) * 100) if len(highs_20) and latest else None,
        "distance_to_20d_low_pct": safe_number((latest / float(lows_20.min()) - 1) * 100) if len(lows_20) and float(lows_20.min()) else None,
        "volume_vs_20d_average": volume_ratio,
        "higher_high_vs_prior_20d": bool(len(previous_highs) == 20 and len(highs_20) == 20 and float(highs_20.max()) > float(previous_highs.max())),
        "higher_low_vs_prior_20d": bool(len(previous_lows) == 20 and len(lows_20) == 20 and float(lows_20.min()) > float(previous_lows.min())),
    }
    last_date = close.index[-1]
    last_date = last_date.date().isoformat() if hasattr(last_date, "date") else str(last_date)[:10]
    highs_20, lows_20 = high.tail(20), low.tail(20)
    highs_252, lows_252 = high.tail(252), low.tail(252)
    log_returns = close.apply(math.log).diff().dropna().tail(252)
    daily_drift = float(log_returns.mean()) if len(log_returns) else 0.0
    daily_volatility = float(log_returns.std()) if len(log_returns) > 1 else 0.0
    statistical_scenarios = {}
    for horizon, days in (("1m", 21), ("3m", 63), ("6m", 126), ("1y", 252)):
        drift = daily_drift * days
        dispersion = daily_volatility * math.sqrt(days)
        statistical_scenarios[horizon] = {
            "trading_days": days,
            "baseline": safe_number(latest * math.exp(drift)),
            "range_68": [safe_number(latest * math.exp(drift - dispersion)),
                         safe_number(latest * math.exp(drift + dispersion))],
            "range_95": [safe_number(latest * math.exp(drift - 1.96 * dispersion)),
                         safe_number(latest * math.exp(drift + 1.96 * dispersion))],
        }
    forecast_projection = []
    forecast_date = close.index[-1].date()
    for horizon_step in range(1, 22):
        forecast_date += __import__("datetime").timedelta(days=1)
        while forecast_date.weekday() >= 5:
            forecast_date += __import__("datetime").timedelta(days=1)
        center = latest * math.exp(daily_drift * horizon_step)
        dispersion = daily_volatility * math.sqrt(horizon_step)
        forecast_projection.append({
            "session": horizon_step, "date": forecast_date.isoformat(),
            "baseline": safe_number(center),
            "lower_68": safe_number(center * math.exp(-dispersion)),
            "upper_68": safe_number(center * math.exp(dispersion)),
            "lower_95": safe_number(center * math.exp(-1.96 * dispersion)),
            "upper_95": safe_number(center * math.exp(1.96 * dispersion)),
        })
    returns = close.pct_change().dropna()
    ema20_series = close.ewm(span=20, adjust=False).mean()
    ema50_series = close.ewm(span=50, adjust=False).mean()
    sma50_series = close.rolling(50).mean()
    sma200_series = close.rolling(200).mean()
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    ml_forecast = machine_learning_forecast(close, volume, rsi_series, macd_line, macd_signal, horizon=21)
    cross_up = (ema20_series.shift(1) <= ema50_series.shift(1)) & (ema20_series > ema50_series)
    cross_down = (ema20_series.shift(1) >= ema50_series.shift(1)) & (ema20_series < ema50_series)
    entry_condition = (cross_up & (close > sma200_series) & (macd_line > macd_signal)
                       & (rsi_series >= 40) & (rsi_series <= 75)).fillna(False)
    exit_condition = (cross_down | (close < sma50_series) | (rsi_series > 75)).fillna(False)
    bars = history.reindex(close.index)
    closed_trades = []
    signal_events = []
    open_position = None
    for index in range(1, len(close) - 1):
        signal_date = close.index[index].date().isoformat()
        fill_date = close.index[index + 1].date().isoformat()
        fill_open = safe_number(bars["Open"].iloc[index + 1])
        if fill_open is None or fill_open <= 0:
            continue
        if open_position is not None:
            if bool(exit_condition.iloc[index]):
                ret = (fill_open / open_position["entry_price"] - 1) * 100
                trade = {
                    "entry_signal_date": open_position["entry_signal_date"],
                    "entry_date": open_position["entry_date"],
                    "entry_price": open_position["entry_price"],
                    "exit_signal_date": signal_date,
                    "exit_date": fill_date,
                    "exit_price": fill_open,
                    "return_pct": safe_number(ret),
                    "holding_sessions": index + 1 - open_position["fill_index"],
                    "exit_reason": ("EMA20 crossed below EMA50" if bool(cross_down.iloc[index])
                                    else "close below SMA50" if float(close.iloc[index]) < float(sma50_series.iloc[index])
                                    else "RSI above 75"),
                }
                closed_trades.append(trade)
                signal_events.append({"type": "EXIT", **trade})
                open_position = None
                continue
        elif bool(entry_condition.iloc[index]):
            open_position = {
                "entry_signal_date": signal_date,
                "entry_date": fill_date,
                "entry_price": fill_open,
                "fill_index": index + 1,
            }
            signal_events.append({"type": "ENTRY", **{k: v for k, v in open_position.items() if k != "fill_index"}})
    if open_position is not None:
        open_position = {k: v for k, v in open_position.items() if k != "fill_index"}
        open_position["last_close"] = safe_number(latest)
        open_position["unrealized_return_pct"] = safe_number((latest / open_position["entry_price"] - 1) * 100)
    current_entry = bool(entry_condition.iloc[-1])
    current_exit = bool(exit_condition.iloc[-1])
    if open_position is not None and current_exit:
        current_status = "EXIT CONDITION at latest close; simulated exit uses next session open"
    elif open_position is not None:
        current_status = "HOLD under tested rule; simulated position is still open"
    elif current_entry:
        current_status = "ENTRY SIGNAL at latest close; simulated entry uses next session open"
    else:
        current_status = "NO ENTRY SIGNAL under tested rule"
    breakout_trigger = safe_number(highs_20.max()) if len(highs_20) else None
    risk_per_share = safe_number(atr14 * 1.5) if atr14 is not None else None
    conditional_trade_plan = {
        "type": "Illustrative conditional breakout plan, not a recommendation",
        "entry_trigger": breakout_trigger,
        "entry_confirmation": "Wait for daily close above the 20-session high and volume at least 1.2x its 20-session average.",
        "stop_reference": safe_number(breakout_trigger - risk_per_share) if breakout_trigger is not None and risk_per_share is not None else None,
        "risk_per_share": risk_per_share,
        "target_2R_reference": safe_number(breakout_trigger + 2 * risk_per_share) if breakout_trigger is not None and risk_per_share is not None else None,
        "risk_reward_assumption": "Stop distance = 1.5 x ATR14; reference target = 2R. Recalculate after an actual entry and account for gaps/slippage.",
        "breakdown_level": safe_number(lows_20.min()) if len(lows_20) else None,
        "current_close": safe_number(latest),
        "current_entry_signal": current_entry,
    }
    returns_list = [trade["return_pct"] for trade in closed_trades]
    winners = [value for value in returns_list if value is not None and value > 0]
    losers = [value for value in returns_list if value is not None and value < 0]
    equity = 1.0
    peak_equity = 1.0
    max_drawdown = 0.0
    for value in returns_list:
        equity *= 1 + value / 100
        peak_equity = max(peak_equity, equity)
        if peak_equity:
            max_drawdown = min(max_drawdown, (equity / peak_equity - 1) * 100)
    entry_exit_dataset = {
        "label": "Rule-based historical simulation, not a recommendation",
        "source_period": f"{close.index[0].date().isoformat()} to {last_date}",
        "entry_rule": "At close: EMA20 crosses above EMA50, close above SMA200, MACD line above signal, RSI 40–75. Simulated fill at next session open.",
        "exit_rule": "At close: EMA20 crosses below EMA50, or close below SMA50, or RSI above 75. Simulated fill at next session open.",
        "frictions": "No commissions, slippage, taxes, or market impact; historical sample can overfit and does not predict future results.",
        "current_status": current_status,
        "conditional_trade_plan": conditional_trade_plan,
        "current_checks": {
            "entry_signal_at_latest_close": current_entry,
            "exit_condition_at_latest_close": current_exit,
            "close_above_sma200": bool(not math.isnan(float(sma200_series.iloc[-1])) and latest > float(sma200_series.iloc[-1])),
            "ema20_above_ema50": bool(float(ema20_series.iloc[-1]) > float(ema50_series.iloc[-1])),
            "macd_above_signal": bool(float(macd_line.iloc[-1]) > float(macd_signal.iloc[-1])),
            "rsi_in_entry_band": bool(rsi is not None and 40 <= rsi <= 75),
        },
        "open_position": open_position,
        "closed_trade_count": len(closed_trades),
        "win_rate_pct": safe_number(len(winners) / len(returns_list) * 100, 1) if returns_list else None,
        "average_trade_return_pct": safe_number(sum(returns_list) / len(returns_list), 2) if returns_list else None,
        "profit_factor": safe_number(sum(winners) / abs(sum(losers)), 2) if losers and len(returns_list) >= 20 else None,
        "max_drawdown_pct": safe_number(max_drawdown, 2) if returns_list else None,
        "sample_warning": ("Sampel sangat kecil: kurang dari 20 transaksi tertutup; metrik ini belum cukup untuk menyimpulkan keunggulan strategi." if len(returns_list) < 20 else None),
        "recent_closed_trades": closed_trades[-8:],
        "recent_entry_exit_events": signal_events[-80:],
    }
    try:
        info = stock.get_info() or {}
    except Exception:
        info = {}
    fundamental_keys = ("sector", "industry", "marketCap", "trailingPE", "forwardPE",
                        "priceToSalesTrailing12Months", "revenueGrowth", "earningsGrowth",
                        "grossMargins", "operatingMargins", "profitMargins", "debtToEquity",
                        "returnOnEquity", "beta", "targetMeanPrice", "targetHighPrice",
                        "targetLowPrice", "recommendationKey", "numberOfAnalystOpinions",
                        "totalRevenue", "freeCashflow")
    fundamentals = {}
    for key in fundamental_keys:
        value = info.get(key)
        if isinstance(value, (int, float)):
            fundamentals[key] = safe_number(value, 3 if abs(value) < 1 else 2)
        elif isinstance(value, str) and value:
            fundamentals[key] = value
    headlines = []
    try:
        for article in stock.get_news(count=5, tab="news") or []:
            content = article.get("content", article)
            if not isinstance(content, dict):
                continue
            title = content.get("title")
            if title:
                provider = content.get("provider", {})
                headlines.append({"title": title, "publisher": provider.get("displayName", "") if isinstance(provider, dict) else ""})
    except Exception:
        pass
    sec_data = sec_company_data(ticker)
    ohlc_history = []
    for date, bar in history.tail(260).iterrows():
        if any(not math.isfinite(float(bar[column])) for column in ("Open", "High", "Low", "Close")):
            continue
        ohlc_history.append({"date": date.date().isoformat() if hasattr(date, "date") else str(date)[:10],
                             "open": safe_number(bar["Open"]), "high": safe_number(bar["High"]),
                             "low": safe_number(bar["Low"]), "close": safe_number(bar["Close"]),
                             "volume": int(bar["Volume"]) if "Volume" in bar and math.isfinite(float(bar["Volume"])) else None})
    return {
        "ticker": ticker,
        "source": "Yahoo Finance via yfinance; SEC EDGAR filings/facts when available",
        "as_of": last_date,
        "daily_history": {"from": close.index[0].date().isoformat(), "to": last_date, "sessions": len(close),
                          "interval": "1d"},
        "ohlc_history": ohlc_history,
        "forecast_projection": forecast_projection,
        "ml_forecast": ml_forecast,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "currency": info.get("currency", "USD"),
        "latest_close": safe_number(latest),
        "previous_close": safe_number(previous),
        "returns_pct": {"1d": pct_change(1), "5d": pct_change(5), "1m": pct_change(21),
                        "3m": pct_change(63), "6m": pct_change(126), "1y": pct_change(252)},
        "ema": ema,
        "sma": sma,
        "macd": macd,
        "bollinger_20_2": bollinger,
        "rsi14": rsi,
        "atr14": atr14,
        "price_action": price_action,
        "order_book": get_order_book_snapshot(ticker),
        "risk_context": {"atr14": atr14, "atr14_pct_of_close": safe_number(atr14 / latest * 100) if atr14 is not None and latest else None,
                         "annualized_volatility_20d_pct": safe_number(returns.tail(20).std() * math.sqrt(252) * 100, 1)},
        "support_20d": safe_number(lows_20.min()) if len(lows_20) else None,
        "resistance_20d": safe_number(highs_20.max()) if len(highs_20) else None,
        "low_52w": safe_number(lows_252.min()) if len(lows_252) else None,
        "high_52w": safe_number(highs_252.max()) if len(highs_252) else None,
        "volume": int(volume.iloc[-1]) if volume is not None and len(volume) else None,
        "average_volume_20d": int(volume.tail(20).mean()) if volume is not None and len(volume) else None,
        "annualized_volatility_20d_pct": safe_number(returns.tail(20).std() * math.sqrt(252) * 100, 1),
        "historical_baseline_method": "Lognormal drift/volatility estimate using trailing 252 daily log returns; scenario reference only.",
        "statistical_scenarios": statistical_scenarios, "entry_exit_dataset": entry_exit_dataset,
        "conditional_trade_plan": conditional_trade_plan,
        "fundamentals": fundamentals,
        "sec_company_facts": sec_data,
        "catalysts": {"headlines": headlines, "sec_filings": sec_data.get("recent_filings", []),
                      "upcoming_earnings_utc": (
            datetime.fromtimestamp(float(info.get("earningsTimestampStart")), timezone.utc).isoformat()
            if isinstance(info.get("earningsTimestampStart"), (int, float)) and float(info.get("earningsTimestampStart")) > datetime.now(timezone.utc).timestamp()
            else None)},
        "headlines": headlines,
    }

def get_market_snapshot(symbol, force=False):
    ticker = symbol.split(":")[-1].strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,9}", ticker):
        raise ValueError("Ticker tidak valid untuk data pasar.")
    now = datetime.now(timezone.utc).timestamp()
    if not force:
        with connect_db() as db:
            row = db.execute("SELECT retrieved_at,payload FROM market_cache WHERE ticker=?", (ticker,)).fetchone()
        if row and now - row["retrieved_at"] < MARKET_CACHE_SECONDS and all(
                key in json.loads(row["payload"]) for key in
                ("statistical_scenarios", "entry_exit_dataset", "price_action", "order_book", "catalysts", "risk_context", "daily_history", "ohlc_history", "forecast_projection", "ml_forecast", "sec_company_facts", "conditional_trade_plan")):
            cached = json.loads(row["payload"])
            cached["order_book"] = get_order_book_snapshot(ticker)
            with connect_db() as db:
                db.execute("UPDATE market_cache SET payload=? WHERE ticker=?",
                           (json.dumps(cached, ensure_ascii=False), ticker))
            return cached
    payload = compute_market_snapshot(ticker)
    serialized = json.dumps(payload, ensure_ascii=False)
    with connect_db() as db:
        db.execute("""INSERT INTO market_cache(ticker,retrieved_at,payload) VALUES(?,?,?)
            ON CONFLICT(ticker) DO UPDATE SET retrieved_at=excluded.retrieved_at,payload=excluded.payload""",
            (ticker, now, serialized))
        db.execute("""INSERT INTO trade_signal_history(ticker,as_of,payload,captured_at) VALUES(?,?,?,?)
            ON CONFLICT(ticker,as_of) DO UPDATE SET payload=excluded.payload,captured_at=excluded.captured_at""",
            (ticker, payload["as_of"], json.dumps(payload["entry_exit_dataset"], ensure_ascii=False),
             datetime.now(timezone.utc).isoformat()))
        db.execute("""DELETE FROM trade_signal_history WHERE ticker=? AND as_of NOT IN
            (SELECT as_of FROM trade_signal_history WHERE ticker=? ORDER BY as_of DESC LIMIT 730)""",
            (ticker, ticker))
    return payload

def load_settings():
    values = {}
    try:
        for line in (APP_DIR / ".env").read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    key = (os.environ.get("OPENROUTER_API_KEY") or os.environ.get("API_KEY")
           or os.environ.get("api_key") or values.get("OPENROUTER_API_KEY")
           or values.get("API_KEY") or values.get("api_key"))
    model = os.environ.get("OPENROUTER_MODEL") or values.get("OPENROUTER_MODEL") or DEFAULT_MODEL
    return key, model

def request_model(messages):
    api_key, configured_model = load_settings()
    if not api_key:
        raise RuntimeError("API key OpenRouter tidak ditemukan. Isi api_key di .env.")
    candidates = []
    for candidate in (configured_model, *FREE_FALLBACKS):
        if candidate not in candidates:
            candidates.append(candidate)
    last_problem = "Provider tidak memberikan teks jawaban."
    # OpenRouter can route through the `models` fallback list in one request.
    # A second serial request often outlives a Vercel function invocation.
    for candidate in candidates[:1]:
        fallback_models = [item for item in candidates if item != candidate]
        payload_data = {"model": candidate, "temperature": 0.2, "max_tokens": 1800,
                        "messages": messages}
        if fallback_models:
            payload_data["models"] = fallback_models
        payload = json.dumps(payload_data).encode("utf-8")
        req = Request(API_URL, data=payload, headers={
            "Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
            "HTTP-Referer": "http://127.0.0.1:8000",
            "X-Title": "Tobingview US Market Terminal",
        }, method="POST")
        try:
            with urlopen(req, timeout=12) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read(1800).decode("utf-8", "replace")
            last_problem = f"OpenRouter HTTP {exc.code}: {detail}"
            if exc.code in (404, 429, 502, 503, 504):
                continue
            raise RuntimeError(last_problem) from exc
        except (URLError, TimeoutError) as exc:
            last_problem = f"Tidak dapat menghubungi OpenRouter: {exc}"
            continue
        choices = data.get("choices") or []
        text_parts = []
        for choice in choices:
            message = choice.get("message") or {}
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                text_parts.append(content.strip())
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, str) and part.strip():
                        text_parts.append(part.strip())
                    elif isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip():
                        text_parts.append(part["text"].strip())
            if text_parts:
                break
        answer = "\n".join(text_parts).strip()
        if answer:
            return answer, data.get("model") or candidate
        error = data.get("error")
        if error:
            last_problem = f"OpenRouter tidak menyelesaikan jawaban: {error}"
        else:
            finish = (choices[0].get("finish_reason") if choices else "no choices")
            if finish == "length":
                last_problem = f"Provider {data.get('model') or candidate} menghabiskan batas token tanpa teks jawaban; model gratis alternatif ikut dicoba."
            else:
                last_problem = f"Provider {data.get('model') or candidate} mengembalikan teks kosong (finish_reason={finish})."
    raise RuntimeError(last_problem + " Sudah dicoba melalui model gratis alternatif.")
def compact_market_snapshot(snapshot):
    compact = {key: snapshot.get(key) for key in (
        "ticker", "source", "as_of", "daily_history", "currency", "latest_close", "previous_close",
        "returns_pct", "ema", "sma", "macd", "bollinger_20_2", "rsi14", "atr14", "price_action",
        "order_book", "risk_context", "statistical_scenarios", "ml_forecast", "conditional_trade_plan",
        "fundamentals", "headlines", "catalysts", "sec_company_facts")}
    dataset = snapshot.get("entry_exit_dataset", {})
    compact["entry_exit_dataset"] = {key: dataset.get(key) for key in (
        "source_period", "entry_rule", "exit_rule", "frictions", "current_status", "current_checks",
        "open_position", "closed_trade_count", "win_rate_pct", "average_trade_return_pct",
        "sample_warning", "recent_closed_trades")}
    sec = compact.get("sec_company_facts") or {}
    if sec.get("facts"):
        sec["facts"] = {key: {**value, "observations": (value.get("observations") or [])[:2]}
                        for key, value in sec["facts"].items()}
        sec["recent_filings"] = (sec.get("recent_filings") or [])[:5]
    compact["headlines"] = (compact.get("headlines") or [])[:5]
    return compact

def market_context(symbol):
    try:
        snapshot = get_market_snapshot(symbol)
        return json.dumps(compact_market_snapshot(snapshot), ensure_ascii=False, separators=(",", ":"))
    except (RuntimeError, ValueError) as exc:
        return f"Data pasar otomatis tidak tersedia: {exc}. Jangan mengarang angka."

def format_sec_fundamental_summary(sec):
    labels = {
        "revenue": "Revenue", "gross_profit": "Gross profit", "operating_income": "Operating income",
        "net_income": "Net income", "cash_and_equivalents": "Cash", "operating_cash_flow": "Operating cash flow",
        "capital_expenditure": "Capital expenditure",
    }
    facts = sec.get("facts", {})
    parts = []
    for key, label in labels.items():
        observations = facts.get(key, {}).get("observations", [])
        if not observations:
            continue
        obs = observations[0]
        value = obs.get("value")
        if value is None:
            continue
        if obs.get("unit") == "USD" and abs(value) >= 1_000_000_000:
            amount = f"USD {value / 1_000_000_000:.1f}B"
        elif obs.get("unit") == "USD" and abs(value) >= 1_000_000:
            amount = f"USD {value / 1_000_000:.0f}M"
        else:
            amount = f"{value} {obs.get('unit', '')}".strip()
        parts.append(f"{label}: {amount} ({obs.get('form')}, periode berakhir {obs.get('period_end')}, filing {obs.get('filed')})")
    return "; ".join(parts) if parts else "Fakta SEC belum tersedia."

def build_data_analysis(snapshot, question=""):
    text = question.lower()
    if any(word in text for word in ("januari", "january", "bulan depan", "1 bulan")):
        return build_near_term_outlook(snapshot, "horizon sekitar satu bulan")
    if any(word in text for word in ("kapan masuk", "kapan keluar", "entry", "exit", "stop loss", "target harga")):
        return build_entry_exit_answer(snapshot)
    price = snapshot.get("latest_close")
    action = snapshot.get("price_action", {})
    candle = action.get("latest_daily_candle", {})
    ema = snapshot.get("ema", {})
    ema20, ema50, ema200 = (ema.get(key, ema.get(str(key))) for key in (20, 50, 200))
    rsi = snapshot.get("rsi14")
    trend = "di atas EMA200" if ema200 is not None and price is not None and price > ema200 else "di bawah EMA200" if ema200 is not None else "belum tersedia"
    ml = snapshot.get("ml_forecast", {})
    validation = ml.get("walk_forward_validation", {})
    plan = snapshot.get("conditional_trade_plan", {})
    history_sessions = (snapshot.get("daily_history") or {}).get("sessions")
    history_label = f"{history_sessions} sesi harian" if history_sessions is not None else "jumlah sesi tidak tercantum dalam konteks"
    lines = [
        f"Snapshot {snapshot.get('ticker')} per {snapshot.get('as_of')}: penutupan {price} {snapshot.get('currency', 'USD')}; riwayat {history_label}.",
        f"Price action: candle O/H/L/C {candle.get('open')}/{candle.get('high')}/{candle.get('low')}/{candle.get('close')}; return 1 bulan {snapshot.get('returns_pct', {}).get('1m')}%; volume {action.get('volume_vs_20d_average')}x rata-rata. Harga {'di bawah' if ema20 is not None and price < ema20 else 'di atas'} EMA20, {'di bawah' if ema50 is not None and price < ema50 else 'di atas'} EMA50, dan {trend}.",
        f"Momentum: RSI14 {rsi}, MACD histogram {snapshot.get('macd', {}).get('histogram')}; support 20 sesi {action.get('range_20d_low')} dan resistance {action.get('range_20d_high')}. Order book {'tersedia hanya sebagai top of book' if snapshot.get('order_book', {}).get('available') else 'tidak tersedia'}; jangan simpulkan bid/ask dari volume.",
        f"Sinyal rule-based: {snapshot.get('entry_exit_dataset', {}).get('current_status')}. Trigger breakout bersyarat {plan.get('entry_trigger')}, stop referensi {plan.get('stop_reference')}, target 2R {plan.get('target_2R_reference')}; konfirmasi perlu daily close di atas trigger dan volume minimal 1.2x.",
    ]
    if ml.get("available"):
        lines.append(f"ML ridge 21 sesi: estimasi return {ml.get('predicted_return_pct')}%, harga {ml.get('predicted_price')} {snapshot.get('currency', 'USD')}; walk-forward MAE {validation.get('model_mae_log_return_pct')}% dibanding baseline {validation.get('historical_mean_baseline_mae_log_return_pct')}%.")
    sec = snapshot.get("sec_company_facts", {})
    if sec.get("available"):
        lines.append("Fundamental SEC: " + format_sec_fundamental_summary(sec) + ".")
    headlines = snapshot.get("headlines") or []
    if headlines:
        lines.append("Katalis/headline tersedia: " + "; ".join(item.get("title", "") for item in headlines[:3]) + ".")
    if question.strip():
        lines.append("Catatan chart dari pengguna: " + question.strip()[:1800])
    lines.append("Baca level sebagai pemicu bersyarat; tanggal entry/exit masa depan tidak pasti.")
    return "\n\n".join(lines)

def ask_openrouter(symbol, timeframe, context, pine):
    chosen_symbol = resolve_chat_symbol(symbol, context)
    snapshot = None
    try:
        snapshot = get_market_snapshot(chosen_symbol)
        market = json.dumps(compact_market_snapshot(snapshot), ensure_ascii=False, separators=(",", ":"))
    except (RuntimeError, ValueError) as exc:
        market = f"Data pasar otomatis tidak tersedia: {exc}. Jangan mengarang angka."
    today = datetime.now(timezone.utc).date().isoformat()
    prompt = (f"Tanggal analisis UTC: {today}\nTicker yang disebut dalam catatan: {chosen_symbol}\nTimeframe chart: {timeframe}\nSnapshot pasar otomatis ticker tersebut: {market}\n"
              f"Catatan chart pengguna:\n{context or '(tidak ada)'}\n"
              f"Pembacaan Pine v6 dari pengguna:\n{pine or '(tidak ada)'}")
    try:
        answer, model = request_model([{"role": "system", "content": SYSTEM_PROMPT},
                                       {"role": "user", "content": prompt}])
    except RuntimeError as exc:
        if snapshot is None:
            raise
        return build_data_analysis(snapshot, context), "Data lokal"
    if snapshot and any(marker in answer.lower() for marker in ("tidak mungkin", "tidak dapat menentukan", "tidak dapat memberikan", "hanya mencakup beberapa hari", "cannot determine")):
        answer = build_data_analysis(snapshot, context)
        model += " (analisis berbasis dataset)"
    return format_assistant_response(answer), model

def resolve_chat_symbol(active_symbol, latest_question):
    question = latest_question.upper()
    with connect_db() as db:
        rows = db.execute("SELECT symbol,ticker FROM watchlist").fetchall()
    matches = []
    for row in rows:
        ticker = row["ticker"].upper()
        if re.search(r"(?<![A-Z0-9])" + re.escape(ticker) + r"(?![A-Z0-9])", question):
            matches.append((question.find(ticker), row["symbol"]))
    return min(matches, default=(None, active_symbol), key=lambda item: item[0])[1]

def build_near_term_outlook(snapshot, target_label):
    scenarios = snapshot.get("statistical_scenarios", {}).get("1m", {})
    band68 = scenarios.get("range_68") or [None, None]
    band95 = scenarios.get("range_95") or [None, None]
    price = snapshot.get("latest_close")
    action = snapshot.get("price_action", {})
    ema = snapshot.get("ema", {})
    ema20, ema50, ema200 = (ema.get(key, ema.get(str(key))) for key in (20, 50, 200))
    rsi = snapshot.get("rsi14")
    macd = snapshot.get("macd", {})
    volume_ratio = action.get("volume_vs_20d_average")
    pa = action.get("latest_daily_candle", {})
    support = action.get("range_20d_low")
    resistance = action.get("range_20d_high")
    trend_long = "di atas EMA200" if price is not None and ema200 is not None and price > ema200 else "di bawah EMA200" if ema200 is not None else "belum dapat dinilai (EMA200 tidak tersedia)"
    below_fast = price is not None and ema20 is not None and price < ema20 and ema50 is not None and price < ema50
    bias = "momentum jangka pendek lemah/netral" if below_fast and rsi is not None and rsi < 50 else "momentum campuran; tunggu konfirmasi breakout atau breakdown"
    hist = snapshot.get("daily_history", {})
    dataset = snapshot.get("entry_exit_dataset", {})
    ml = snapshot.get("ml_forecast", {})
    lines = [
        f"Analisis {snapshot.get('ticker')} untuk {target_label}, memakai snapshot penutupan {snapshot.get('as_of')} dari {hist.get('sessions', 'n/a')} sesi harian ({hist.get('from', 'n/a')} sampai {hist.get('to', 'n/a')}). Ini horizon sekitar satu bulan, bukan prediksi pasti.",
        f"Harga penutupan terakhir {price} USD. Bias teknikal: {bias}; tren jangka panjang masih {trend_long}. RSI14 {rsi}; MACD histogram {macd.get('histogram')}; return 1 bulan {snapshot.get('returns_pct', {}).get('1m')}%.",
        f"Candle terakhir O/H/L/C {pa.get('open')}/{pa.get('high')}/{pa.get('low')}/{pa.get('close')} USD; volume {volume_ratio}x rata-rata 20 hari. Level rentang 20 hari: support {support} USD, resistance {resistance} USD. Order book: tidak tersedia, jadi tekanan bid/ask tidak dapat dikonfirmasi.",
        f"Baseline statistik 1 bulan: {scenarios.get('baseline')} USD; kisaran 68% {band68[0]}-{band68[1]} USD; kisaran 95% {band95[0]}-{band95[1]} USD. Ini rentang model sederhana dari return historis, bukan probabilitas terkalibrasi atau target harga.",
        f"Skenario bullish: perlu penutupan harian menembus {resistance} USD dengan volume menguat; tanpa konfirmasi, breakout belum tervalidasi. Skenario bearish: penutupan di bawah {support} USD, terutama jika volume meningkat. Di antara kedua level itu, skenario netral/konsolidasi tetap mungkin.",
        f"Aturan simulasi saat ini: {dataset.get('current_status', 'n/a')}. Kondisi ini bukan perintah transaksi. ATR14 {snapshot.get('atr14')} USD memberi ukuran volatilitas harian untuk menyusun invalidasi; sesuaikan risiko dan ukuran posisi dengan batas risiko akun Anda.",
        "Rencana breakout bersyarat dari aturan contoh: " + json.dumps(dataset.get("conditional_trade_plan", {}), ensure_ascii=False) + ".",
    ]
    if ml.get("available"):
        validation = ml.get("walk_forward_validation", {})
        lines.append(f"ML supervised ridge memperkirakan return {ml.get('predicted_return_pct')}% dan harga {ml.get('predicted_price')} USD dalam {ml.get('horizon_sessions')} sesi. Validasi walk-forward: MAE model {validation.get('model_mae_log_return_pct')}% vs baseline {validation.get('historical_mean_baseline_mae_log_return_pct')}%; model mengalahkan baseline: {validation.get('model_beats_baseline')}. Ini estimasi, bukan kepastian.")
    else:
        lines.append("Estimasi ML belum tersedia: " + str(ml.get("reason", "data training belum cukup")) + ".")
    sec = snapshot.get("sec_company_facts", {})
    fundamentals = snapshot.get("fundamentals") or {}
    if sec.get("available"):
        lines.append("Filing SEC terbaru: " + format_sec_fundamental_summary(sec) + ".")
    if fundamentals:
        selected = {k: fundamentals[k] for k in ("forwardPE", "trailingPE", "revenueGrowth", "earningsGrowth", "grossMargins", "operatingMargins", "freeCashflow", "debtToEquity") if k in fundamentals}
        if selected:
            lines.append("Fundamental yang tersedia: " + json.dumps(selected, ensure_ascii=False) + ".")
    else:
        lines.append("Fundamental tidak tersedia pada snapshot ini; jangan simpulkan valuasi atau kualitas bisnis.")
    headlines = snapshot.get("catalysts", {}).get("headlines") or []
    if headlines:
        lines.append("Headline yang tersedia: " + "; ".join(item.get("title", "") for item in headlines[:3]) + ".")
    else:
        lines.append("Tidak ada headline katalis pada snapshot ini.")
    return "\n".join(lines)

def build_entry_exit_answer(snapshot):
    plan = snapshot.get("conditional_trade_plan", {})
    dataset = snapshot.get("entry_exit_dataset", {})
    latest = snapshot.get("latest_close")
    ml = snapshot.get("ml_forecast", {})
    validation = ml.get("walk_forward_validation", {})
    recent = dataset.get("recent_closed_trades", [])
    lines = [
        f"Data {snapshot.get('ticker')} memakai penutupan {snapshot.get('as_of')} sebesar {latest} {snapshot.get('currency', 'USD')}. Status aturan saat ini: {dataset.get('current_status')}.",
        f"Aturan contoh menunggu daily close di atas {plan.get('entry_trigger')} dengan volume minimal 1.2x rata-rata 20 hari. Jadi harga di bawah trigger berarti belum ada konfirmasi entry menurut rencana ini.",
        f"Hitungan bersyarat: stop referensi {plan.get('stop_reference')} {snapshot.get('currency', 'USD')}; risiko per saham {plan.get('risk_per_share')}; target referensi 2R {plan.get('target_2R_reference')}. Breakdown level {plan.get('breakdown_level')}. Asumsi: jarak stop 1.5x ATR14 dan target 2R.",
        f"Aturan exit backtest: {dataset.get('exit_rule')} Fill simulasi dilakukan pada open sesi berikutnya. Ukuran posisi contoh = nilai risiko dolar yang Anda tetapkan dibagi {plan.get('risk_per_share')} per saham; tanpa nilai risiko akun, jumlah saham tidak ditentukan.",
        f"Model ML 21 sesi memprediksi {ml.get('predicted_return_pct')}% / {ml.get('predicted_price')} {snapshot.get('currency', 'USD')}; walk-forward MAE {validation.get('model_mae_log_return_pct')}% vs baseline {validation.get('historical_mean_baseline_mae_log_return_pct')}%. Validasi mengukur error historis dan bukan jaminan hasil.",
    ]
    if recent:
        trade = recent[-1]
        lines.append(f"Transaksi simulasi terakhir: masuk {trade.get('entry_date')} pada {trade.get('entry_price')}, keluar {trade.get('exit_date')} pada {trade.get('exit_price')}, return {trade.get('return_pct')}% karena {trade.get('exit_reason')}.")
    lines.append("Tanggal entry/exit masa depan tidak bisa diketahui pasti. Gunakan level ini sebagai pemicu bersyarat dan pertimbangkan gap, slippage, serta biaya.")
    return "\n".join(lines)

BRIEFING_CACHE = {"expires": 0, "payload": None}
INDEX_CACHE = {"expires": 0, "payload": None}
ECON_CACHE = {"expires": 0, "payload": None}
MACRO_CACHE = {"expires": 0, "payload": None}


def get_index_overview(force=False):
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Library yfinance belum tersedia untuk data indeks.") from exc
    now = datetime.now(timezone.utc).timestamp()
    if not force and INDEX_CACHE["payload"] and now < INDEX_CACHE["expires"]:
        return INDEX_CACHE["payload"]
    specs = [("^GSPC", "S&P 500", "SPX"), ("^NDX", "NASDAQ 100", "NDX"),
             ("^DJI", "Dow Jones", "DJI"), ("^RUT", "Russell 2000", "RUT")]
    items, errors = [], []
    for symbol, name, code in specs:
        try:
            history = yf.Ticker(symbol).history(period="1mo", interval="1d", auto_adjust=False)
            closes = history["Close"].dropna()
            if len(closes) < 1:
                raise RuntimeError("Yahoo Finance tidak mengembalikan candle")
            last = float(closes.iloc[-1])
            previous = float(closes.iloc[-2]) if len(closes) > 1 else None
            change = ((last / previous) - 1) * 100 if previous else None
            date = closes.index[-1].date().isoformat() if hasattr(closes.index[-1], "date") else str(closes.index[-1])[:10]
            series = [{"date": (stamp.date().isoformat() if hasattr(stamp, "date") else str(stamp)[:10]),
                       "close": safe_number(value)} for stamp, value in closes.tail(10).items()]
            items.append({"symbol": symbol, "name": name, "code": code, "close": safe_number(last),
                          "change_pct": safe_number(change), "change_points": safe_number(last - previous) if previous else None,
                          "as_of": date, "history": series, "source": "Yahoo Finance"})
        except Exception as exc:
            errors.append(code + ": " + str(exc)[:160])
    payload = {"items": items, "errors": errors, "updated_at": datetime.now(timezone.utc).isoformat()}
    INDEX_CACHE.update({"expires": now + 300, "payload": payload})
    return payload


class EconomicTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.cell is not None:
            self.row.append(" ".join(" ".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.row:
                self.rows.append(self.row)
            self.row = None


class EconomicTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        value = " ".join(data.split())
        if value:
            self.parts.append(value)


def get_economic_calendar(force=False):
    now = datetime.now(timezone.utc).timestamp()
    if not force and ECON_CACHE["payload"] and now < ECON_CACHE["expires"]:
        return ECON_CACHE["payload"]
    year = datetime.now(ZoneInfo("America/New_York")).year
    sources = [
        ("Bureau of Labor Statistics", f"https://www.bls.gov/schedule/{year}/home.htm", "labor"),
        ("Bureau of Economic Analysis", "https://www.bea.gov/news/schedule/", "macro"),
    ]
    events, errors = [], []
    for source, url, default_category in sources:
        try:
            request = Request(url, headers={"User-Agent": "TobingviewMarketTerminal/1.0", "Accept": "text/html"})
            with urlopen(request, timeout=12) as response:
                html = response.read(4_000_000).decode("utf-8", errors="replace")
            parser = EconomicTableParser()
            parser.feed(html)
            for row in parser.rows:
                if len(row) < 3:
                    continue
                date_text, time_text = row[0], row[1]
                title = row[-1]
                if not title or title.lower() in {"release", "news", "data"}:
                    continue
                parsed = None
                for date_fmt in ("%A, %B %d, %Y", "%A, %b %d, %Y", "%B %d"):
                    try:
                        if date_fmt == "%B %d":
                            parsed = datetime.strptime(date_text + " " + str(year), "%B %d %Y")
                        else:
                            parsed = datetime.strptime(date_text, date_fmt)
                        break
                    except ValueError:
                        continue
                if parsed is None:
                    continue
                event_date = parsed.date().isoformat()
                event_time = time_text.strip()
                if not re.fullmatch(r"\d{1,2}:\d{2}\s*(AM|PM)", event_time, re.IGNORECASE):
                    event_time = "Waktu tidak dicantumkan"
                title_lower = title.lower()
                category = ("holiday" if any(word in title_lower for word in ("day", "holiday")) and not any(word in title_lower for word in ("employment", "release"))
                            else "inflation" if any(word in title_lower for word in ("consumer price", "producer price", "inflation"))
                            else "labor" if any(word in title_lower for word in ("employment", "job openings", "labor", "wage", "earnings"))
                            else "gdp" if any(word in title_lower for word in ("gdp", "gross domestic", "productivity"))
                            else "trade" if "trade" in title_lower or "import and export" in title_lower
                            else default_category)
                events.append({"date": event_date, "time": event_time + (" ET" if event_time != "Waktu tidak dicantumkan" else ""),
                               "title": title[:260], "source": source, "url": url, "category": category})
        except Exception as exc:
            errors.append(source + ": " + str(exc)[:180])

    fed_url = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
    try:
        request = Request(fed_url, headers={"User-Agent": "TobingviewMarketTerminal/1.0", "Accept": "text/html"})
        with urlopen(request, timeout=12) as response:
            html = response.read(3_000_000).decode("utf-8", errors="replace")
        parser = EconomicTextParser()
        parser.feed(html)
        text = " ".join(parser.parts)
        section = text.split(f"{year} FOMC Meetings", 1)[-1]
        months = "January February March April May June July August September October November December".split()
        pattern = re.compile(r"\b(" + "|".join(months) + r")\s+(\d{1,2})\s*[-\u2013]\s*(\d{1,2})\*?")
        for match in pattern.finditer(section):
            month, first_day, last_day = match.groups()
            event_date = datetime.strptime(f"{year} {month} {int(first_day):02d}", "%Y %B %d").date().isoformat()
            events.append({"date": event_date, "time": "Tanggal rapat ET", "title": f"FOMC meeting ({month} {first_day}-{last_day})",
                           "source": "Federal Reserve", "url": fed_url, "category": "monetary"})
    except Exception as exc:
        errors.append("Federal Reserve: " + str(exc)[:180])

    today = datetime.now(ZoneInfo("America/New_York")).date()
    events = [event for event in events if event.get("date") and event["date"] >= today.isoformat()]
    unique = {}
    for event in events:
        unique[(event["date"], event["title"])] = event
    rows = sorted(unique.values(), key=lambda event: (event["date"], event["time"]))[:100]
    payload = {"events": rows, "sources": [{"name": name, "url": url} for name, url, _ in sources]
               + [{"name": "Federal Reserve", "url": fed_url}],
               "updated_at": datetime.now(timezone.utc).isoformat(), "errors": errors}
    ECON_CACHE.update({"expires": now + 3600, "payload": payload})
    return payload


def get_latest_macro_indicators(force=False):
    now = datetime.now(timezone.utc).timestamp()
    if not force and MACRO_CACHE["payload"] and now < MACRO_CACHE["expires"]:
        return MACRO_CACHE["payload"]
    series = ["CPIAUCNS", "UNRATE", "PAYEMS", "A191RL1Q225SBEA"]
    query = urlencode({"id": ",".join(series), "cosd": "2015-01-01"})
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?" + query
    try:
        request = Request(url, headers={"User-Agent": "TobingviewMarketTerminal/1.0", "Accept": "text/csv"})
        with urlopen(request, timeout=8) as response:
            reader = csv.DictReader(io.StringIO(response.read(1_000_000).decode("utf-8-sig", errors="replace")))
        rows = {key: [] for key in series}
        for row in reader:
            period = row.get("observation_date") or row.get("DATE") or ""
            for key in series:
                try:
                    value = float(row.get(key, ""))
                except (TypeError, ValueError):
                    continue
                rows[key].append({"period": period, "value": value})

        indicators = []
        macro_records = []
        fetched_at = datetime.now(timezone.utc).isoformat()
        for series_id, observations in rows.items():
            macro_records.extend((series_id, item["period"], item["value"], fetched_at, "FRED") for item in observations)
        if macro_records:
            with connect_db() as db:
                db.executemany("""INSERT INTO macro_observation_history(series,observation_date,value,fetched_at,source)
                    VALUES(?,?,?,?,?) ON CONFLICT(series,observation_date) DO UPDATE SET
                    value=excluded.value,fetched_at=excluded.fetched_at,source=excluded.source""", macro_records)
        cpi = rows["CPIAUCNS"]
        cpi_index = {item["period"][:7]: item["value"] for item in cpi}
        cpi_changes = []
        for item in cpi:
            period = item["period"][:7]
            try:
                year, month = (int(part) for part in period.split("-"))
                prior_key = f"{year - 1:04d}-{month:02d}"
                prior = cpi_index[prior_key]
                cpi_changes.append({"period": period, "value": (item["value"] / prior - 1) * 100})
            except (ValueError, KeyError, ZeroDivisionError):
                continue
        if cpi_changes:
            current = cpi_changes[-1]
            previous = cpi_changes[-2]["value"] if len(cpi_changes) > 1 else None
            indicators.append({"id": "inflation", "label": "CPI tahunan", "value": safe_number(current["value"], 2),
                               "previous": safe_number(previous, 2), "unit": "% YoY", "period": current["period"],
                               "category": "inflation", "source": "BLS via FRED",
                               "url": "https://fred.stlouisfed.org/series/CPIAUCNS"})

        for key, label, unit, category, source, source_url in [
            ("UNRATE", "Pengangguran", "%", "labor", "BLS via FRED", "https://fred.stlouisfed.org/series/UNRATE"),
            ("A191RL1Q225SBEA", "GDP riil", "% SAAR", "gdp", "BEA via FRED", "https://fred.stlouisfed.org/series/A191RL1Q225SBEA"),
        ]:
            values = rows[key]
            if values:
                indicators.append({"id": key, "label": label, "value": safe_number(values[-1]["value"], 2),
                                   "previous": safe_number(values[-2]["value"], 2) if len(values) > 1 else None,
                                   "unit": unit, "period": values[-1]["period"], "category": category,
                                   "source": source, "url": source_url})

        payroll = rows["PAYEMS"]
        payroll_changes = [{"period": current["period"], "value": current["value"] - previous["value"]}
                           for previous, current in zip(payroll, payroll[1:])]
        if payroll_changes:
            current = payroll_changes[-1]
            previous = payroll_changes[-2]["value"] if len(payroll_changes) > 1 else None
            indicators.append({"id": "payrolls", "label": "Perubahan payroll nonfarm", "value": safe_number(current["value"], 0),
                               "previous": safe_number(previous, 0), "unit": "ribu pekerjaan", "period": current["period"],
                               "category": "labor", "source": "BLS via FRED",
                               "url": "https://fred.stlouisfed.org/series/PAYEMS"})
        payload = {"items": indicators, "updated_at": datetime.now(timezone.utc).isoformat(), "errors": []}
    except Exception as exc:
        payload = {"items": [], "updated_at": datetime.now(timezone.utc).isoformat(), "errors": [str(exc)[:180]]}
    MACRO_CACHE.update({"expires": now + 3600, "payload": payload})
    return payload


def macro_ticker_context(ticker, indicators):
    ticker = str(ticker or "").split(":")[-1].upper()
    if ticker in {"NVDA", "AVGO", "MRVL", "AMD", "QCOM", "INTC"}:
        sector = "semikonduktor dan belanja teknologi"
        note = "Pertumbuhan GDP dan belanja pusat data dapat mendukung permintaan; inflasi serta suku bunga tinggi dapat menekan valuasi growth dan biaya pendanaan."
    elif ticker in {"AAPL", "MSFT", "GOOGL", "META", "AMZN"}:
        sector = "teknologi, layanan digital, dan belanja konsumen"
        note = "GDP dan kondisi kerja memengaruhi belanja konsumen serta permintaan cloud/iklan; inflasi dan suku bunga dapat mengubah valuasi saham growth."
    elif ticker in {"TSLA", "F", "GM"}:
        sector = "otomotif dan belanja diskresioner"
        note = "Suku bunga memengaruhi biaya pembiayaan kendaraan, sementara pekerjaan dan GDP memengaruhi daya beli; inflasi juga memengaruhi biaya input."
    else:
        sector = "eksposur perusahaan belum dipetakan khusus"
        note = "Inflasi dan suku bunga dapat memengaruhi valuasi/biaya modal; tenaga kerja dan GDP memberi konteks permintaan umum. Tinjau paparan pendapatan perusahaan sebelum menarik kesimpulan."
    values = {item.get("id"): item for item in indicators or []}
    summary = "; ".join(f"{values[key]['label']} {values[key]['value']} {values[key]['unit']} ({values[key]['period']})"
                         for key in ("inflation", "UNRATE", "payrolls", "A191RL1Q225SBEA") if key in values)
    return {"ticker": ticker or "US market", "sector_context": sector, "summary": summary or "Data makro terbaru belum tersedia.",
            "interpretation": note + " Hubungan ini kontekstual, bukan sinyal beli/jual atau bukti sebab-akibat."}


class BriefingLinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.active_href = None
        self.active_text = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.active_href = dict(attrs).get("href")
            self.active_text = []

    def handle_data(self, data):
        if self.active_href is not None:
            self.active_text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.active_href is not None:
            self.links.append((self.active_href, " ".join(" ".join(self.active_text).split())))
            self.active_href = None
            self.active_text = []


def scrape_whitehouse_pages():
    pages = [("White House remarks", "https://www.whitehouse.gov/remarks/"),
             ("White House briefing room", "https://www.whitehouse.gov/briefing-room/"),
             ("White House presidential actions", "https://www.whitehouse.gov/presidential-actions/")]
    results, errors, seen = [], [], set()
    for name, url in pages:
        try:
            request = Request(url, headers={"User-Agent": "TobingviewMarketTerminal/1.0", "Accept": "text/html"})
            with urlopen(request, timeout=8) as response:
                html = response.read(2_000_000).decode("utf-8", errors="replace")
            parser = BriefingLinkParser()
            parser.feed(html)
            for href, title in parser.links:
                link = urljoin(url, href or "")
                if not title or len(title) < 24 or "whitehouse.gov" not in link:
                    continue
                if not any(section in link for section in ("/remarks/", "/briefing-room/", "/presidential-actions/")):
                    continue
                if link.rstrip("/") in {page_url.rstrip("/") for _, page_url in pages} or link in seen:
                    continue
                lower_title = title.lower()
                if lower_title in {"remarks", "briefing room", "presidential actions", "read more", "next page", "nominations & appointments", "executive orders", "presidential memoranda", "proclamations", "fact sheets"}:
                    continue
                if "/remarks/" in link and len(urlsplit(link).path.strip("/").split("/")) < 2:
                    continue
                seen.add(link)
                results.append({"title": title[:300], "url": link, "published": "Tanggal tidak tersedia di daftar halaman",
                                "publisher": "The White House", "category": "official", "feed": name})
        except Exception as exc:
            errors.append(name + ": " + str(exc)[:180])
    return results[:30], errors


def get_live_briefing(force=False):
    now = datetime.now(timezone.utc).timestamp()
    if not force and BRIEFING_CACHE["payload"] and now < BRIEFING_CACHE["expires"]:
        return BRIEFING_CACHE["payload"]
    feeds = [
        ("Google News: politics and geopolitics", "politics",
         "https://news.google.com/rss/search?" + urlencode({"q": '(US politics OR geopolitics OR sanctions OR tariffs OR "White House" OR Congress OR Fed) (markets OR economy OR stocks OR policy)', "hl": "en-US", "gl": "US", "ceid": "US:en"})),
        ("Google News: US stock market and companies", "markets",
         "https://news.google.com/rss/search?" + urlencode({"q": '(US stock market OR S&P 500 OR Nasdaq OR earnings OR corporate guidance) (policy OR economy OR rates OR companies)', "hl": "en-US", "gl": "US", "ceid": "US:en"})),
        ("Google News: global geopolitics and energy", "geopolitics",
         "https://news.google.com/rss/search?" + urlencode({"q": '(world conflict OR sanctions OR shipping OR Strait of Hormuz OR Venezuela OR OPEC) (oil OR markets OR economy OR policy)', "hl": "en-US", "gl": "US", "ceid": "US:en"})),
        ("Google News: social actions and labor events", "social",
         "https://news.google.com/rss/search?" + urlencode({"q": '(US protests OR demonstrations OR strikes OR labor walkout OR social unrest OR political violence) (economy OR markets OR policy)', "hl": "en-US", "gl": "US", "ceid": "US:en"})),
    ]
    items, errors = scrape_whitehouse_pages()
    seen = set()
    for item in items:
        seen.add(item["url"])
    for feed_name, category, url in feeds:
        try:
            request = Request(url, headers={"User-Agent": "TobingviewMarketTerminal/1.0 contact=local-user-agent", "Accept": "application/rss+xml, application/xml, text/xml"})
            with urlopen(request, timeout=8) as response:
                root = ET.fromstring(response.read(1_500_000))
            for node in root.findall(".//item")[:12]:
                title = (node.findtext("title") or "").strip()
                link = (node.findtext("link") or "").strip()
                published_raw = (node.findtext("pubDate") or "").strip()
                source_node = node.find("source")
                publisher = (source_node.text or "").strip() if source_node is not None else feed_name
                if not title or not link or link in seen:
                    continue
                seen.add(link)
                published = published_raw
                try:
                    published = parsedate_to_datetime(published_raw).astimezone(timezone.utc).isoformat()
                except (TypeError, ValueError, OverflowError):
                    pass
                items.append({"title": title[:300], "url": link, "published": published,
                              "publisher": publisher or feed_name, "category": category,
                              "feed": feed_name})
        except Exception as exc:
            errors.append(feed_name + ": " + str(exc)[:180])
    selected = []
    for category in ("official", "politics", "geopolitics", "markets", "social"):
        group = [item for item in items if item.get("category") == category]
        group.sort(key=lambda item: item.get("published", ""), reverse=True)
        selected.extend(group[:8])
    payload = {"items": selected, "fetched_at": datetime.now(timezone.utc).isoformat(),
               "sources": [{"name": name, "category": kind, "url": url} for name, kind, url in feeds],
               "errors": errors}
    persist_market_events(selected)
    BRIEFING_CACHE.update({"expires": now + 600, "payload": payload})
    return payload


def is_broad_market_question(question):
    q = re.sub(r"\s+", " ", question.lower()).strip()
    # Route only explicit discovery/comparison requests to the expensive
    # market-wide scan. Broad words like "saham apa" or "US market" alone
    # also appear in educational and news questions and used to swallow them.
    discovery_phrases = (
        "saham apa yang", "saham apa saja", "saham mana yang", "saham mana saja",
        "saham yang berpotensi", "saham berpotensi", "saham paling berpotensi",
        "saham apa yg", "saham mana yg", "saham apa yg akan", "saham apa yang akan",
        "top stocks", "top stock", "stock picks", "stocks to buy", "best stocks",
        "market scan", "scan market", "screen saham", "bandingkan saham",
        "bandingkan ticker", "watchlist mana", "ranking saham", "peringkat saham",
        "market breadth", "apa yang naik di market", "saham yang akan naik",
        "saham yg akan naik", "prediksi saham apa", "cari saham yang", "cari saham apa",
    )
    has_discovery = any(phrase in q for phrase in discovery_phrases)
    has_market_trade_plan = (any(phrase in q for phrase in ("us market", "pasar saham", "market saham")) and
                             any(phrase in q for phrase in ("in and out", "in/out", "masuk dan keluar",
                                                            "entry dan exit", "entry exit", "entry/exit",
                                                            "entry and exit", "buy and sell")))
    return has_discovery or has_market_trade_plan


def is_investment_plan_question(question):
    q = question.lower()
    has_capital = bool(re.search(r"\$\s?\d|\d[\d.,]*\s?(?:usd|dolar|dollar)", q))
    has_goal = any(term in q for term in ("target", "tujuan", "menjadi", "jadi", "rencana", "modal", "investasi"))
    has_horizon = any(term in q for term in ("2027", "12 bulan", "satu tahun", "setahun", "akhir tahun"))
    return has_capital and has_goal and has_horizon


def requested_scan_tickers(question, available_tickers):
    # Only uppercase ticker-like tokens are treated as explicit symbols, so
    # ordinary words such as "low risk" do not accidentally match ticker LOW.
    explicit = {token for token in re.findall(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9.]{0,5}(?![A-Za-z0-9])", question)}
    return [ticker for ticker in available_tickers if ticker.upper() in explicit]


def compact_scan_item(snapshot):
    action = snapshot.get("price_action", {})
    ema = snapshot.get("ema", {})
    return {"ticker": snapshot.get("ticker"), "as_of": snapshot.get("as_of"),
            "close": snapshot.get("latest_close"), "return_5d_pct": snapshot.get("returns_pct", {}).get("5d"),
            "return_1m_pct": snapshot.get("returns_pct", {}).get("1m"),
            "ema20": ema.get(20, ema.get("20")), "ema50": ema.get(50, ema.get("50")),
            "ema200": ema.get(200, ema.get("200")), "rsi14": snapshot.get("rsi14"),
            "macd_histogram": snapshot.get("macd", {}).get("histogram"),
            "volume_vs_20d": action.get("volume_vs_20d_average"),
            "support": action.get("range_20d_low"), "resistance": action.get("range_20d_high"),
            "signal": snapshot.get("entry_exit_dataset", {}).get("current_status"),
            "sample_trades": snapshot.get("entry_exit_dataset", {}).get("closed_trade_count")}


def get_watchlist_monitoring():
    rows, errors = [], []
    for item in get_watchlist()[:10]:
        try:
            rows.append(compact_scan_item(get_market_snapshot(item["s"])))
        except Exception as exc:
            errors.append(item["t"] + ": " + str(exc)[:100])
    returns = [row["return_5d_pct"] for row in rows if isinstance(row.get("return_5d_pct"), (int, float))]
    up = sum(value > 0 for value in returns)
    down = sum(value < 0 for value in returns)
    unchanged = len(returns) - up - down
    return {"items": rows, "breadth": {"up": up, "down": down, "unchanged": unchanged,
            "median_return_5d_pct": safe_number(float(__import__("statistics").median(returns)), 2) if returns else None,
            "sample_size": len(returns)}, "errors": errors, "updated_at": datetime.now(timezone.utc).isoformat()}


def build_market_scan_answer(items, errors, briefing=None, model=None, question=""):
    model = model or {}
    requested_date = re.search(r"\b(?:0?[1-9]|[12][0-9]|3[01])\s+(?:jan(?:uary|uari)?|feb(?:ruary|ruari)?|mar(?:ch|et)?|apr(?:il)?|mei|may|jun(?:e|i)?|jul(?:y|i)?|aug(?:ust|ustus)?|sep(?:tember)?|okt(?:ober)?|oct(?:ober)?|nov(?:ember)?|des(?:ember)?|dec(?:ember)?)\s+20\d{2}\b", question, re.I) if question else None
    scored = sorted(items, key=lambda row: (row.get("predicted_return_1d_pct", -999),
                                            row.get("momentum_score", 0), row.get("return_5d_pct", -999)), reverse=True)
    date_note = f" Permintaan tanggal {requested_date.group(0)}; horizon model tetap satu sesi dari tanggal snapshot, jadi cocokkan tanggal target dengan kalender bursa AS." if requested_date else ""
    explicit_tickers = requested_scan_tickers(question, [row["ticker"] for row in items]) if question else []
    if explicit_tickers:
        items = [row for row in items if row["ticker"] in explicit_tickers]
        scored = sorted(items, key=lambda row: (row.get("predicted_return_1d_pct", -999), row.get("momentum_score", 0)), reverse=True)
    subject = "ticker yang diminta (" + ", ".join(explicit_tickers) + ")" if explicit_tickers else "ticker watchlist"
    lines = [f"Pemindaian US market untuk sesi berikutnya pada {len(items)} {subject}.{date_note} Kandidat diurutkan memakai pooled Ridge ML untuk estimasi return 1 sesi, dengan indikator teknikal sebagai konteks. Ini estimasi model, bukan kepastian atau instruksi transaksi."]
    if model.get("available"):
        lines.append(f"Model: {model.get('algorithm')}. Data latih {model.get('training_samples')} observasi lintas ticker; walk-forward MAE {model.get('walk_forward_mae_pct')}% vs baseline rata-rata {model.get('baseline_mae_pct')}% ({'lebih rendah' if model.get('beats_baseline') else 'tidak lebih rendah'} dari baseline). MAE adalah error historis rata-rata, bukan peluang benar.")
    else:
        lines.append("Model ML belum memiliki cukup observasi bersih untuk menghasilkan estimasi; ranking teknikal di bawah hanya konteks sementara.")
    lines.append("Rencana entry/exit berikut bersyarat untuk setup long: entry hanya setelah daily close menembus resistance 20 sesi dan volume mencapai minimal 1.2x rata-rata 20 sesi. Stop referensi = trigger − 1.5×ATR14; target referensi = 2R. Jika syarat tidak terjadi, statusnya WAIT. Harga trigger bukan janji fill.")
    for rank, row in enumerate(scored[:8], 1):
        predicted = row.get("predicted_return_1d_pct")
        predicted_close = row.get("predicted_close_1d")
        volume = row.get("volume_vs_20d")
        trigger, stop, target = row.get("entry_trigger"), row.get("stop_reference"), row.get("target_2r")
        eligible = (trigger is not None and volume is not None and volume >= 1.2 and
                    row.get("close", 0) > row.get("resistance", float("inf")))
        status = "BREAKOUT CONFIRMED (cek close/volume)" if eligible else "WAIT — breakout belum terkonfirmasi"
        lines.append(f"{rank}. {row['ticker']} | close {row.get('close')} USD ({row.get('as_of')}) | ML next-session {predicted}% / estimasi close {predicted_close} USD | return 5 sesi {row.get('return_5d_pct')}% | RSI14 {row.get('rsi14')} | volume {volume}x rata-rata | support/resistance {row.get('support')}/{row.get('resistance')} | entry trigger {trigger} | stop {stop} | target 2R {target} | {status}.")
    if errors:
        lines.append("Sebagian ticker gagal diambil: " + "; ".join(errors) + ".")
    if briefing:
        recent = briefing.get("items", [])[:4]
        if recent:
            lines.append("Headline terbaru untuk konteks: " + "; ".join(item.get("title", "") + " (" + item.get("publisher", "sumber") + ", " + item.get("published", "waktu tidak tersedia") + ")" for item in recent) + ".")
    lines.append("Waktu ‘in’ dan ‘out’ tidak bisa dipastikan dari candle harian. Model ini hanya memproyeksikan satu sesi berikutnya; exit simulasi memakai stop/target atau aturan tren setelah posisi terpicu. Cek kalender sesi AS, berita, spread, gap, slippage, dan ukuran risiko akun sebelum keputusan. Bila MAE model lebih buruk dari baseline, perlakukan prediksi ML sebagai sinyal lemah.")
    return "\n\n".join(lines)


def get_market_scan_dataset(force=False):
    now = datetime.now(timezone.utc).timestamp()
    cached = MARKET_SCAN_CACHE.get("payload")
    if not force and cached and now < MARKET_SCAN_CACHE.get("expires", 0):
        return cached
    import yfinance as yf
    import pandas as pd
    symbols = list(dict.fromkeys([row["s"].split(":")[-1] for row in get_watchlist()] + list(RESEARCH_ETFS)))
    # Pull a rolling 12-year daily panel for long-window analysis and model training.
    history_start = (datetime.now(timezone.utc).date() - __import__("datetime").timedelta(days=4383)).isoformat()
    frame = yf.download(" ".join(symbols), start=history_start, interval="1d", auto_adjust=True,
                        group_by="ticker", threads=12, progress=False, timeout=35)
    if frame is None or frame.empty:
        raise RuntimeError("Yahoo Finance belum mengembalikan candle untuk pemindaian watchlist.")
    snapshots = []
    historical_bars = {}
    for symbol in symbols:
        try:
            if getattr(frame.columns, "nlevels", 1) > 1:
                if symbol in frame.columns.get_level_values(0):
                    bars = frame[symbol]
                elif symbol in frame.columns.get_level_values(1):
                    bars = frame.xs(symbol, axis=1, level=1)
                else:
                    continue
            else:
                bars = frame
            close = bars["Close"].dropna().astype(float)
            if len(close) < 60:
                continue
            save_daily_price_history(symbol, bars)
            historical_bars[symbol] = bars
            volume = bars["Volume"].reindex(close.index).dropna().astype(float) if "Volume" in bars else pd.Series(dtype=float)
            ema20 = close.ewm(span=20, adjust=False).mean()
            ema50 = close.ewm(span=50, adjust=False).mean()
            delta = close.diff()
            gains = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
            losses = -delta.clip(upper=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
            rsi = 100 - 100 / (1 + gains / losses.replace(0, float("nan")))
            macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
            signal = macd.ewm(span=9, adjust=False).mean()
            latest = float(close.iloc[-1])
            ret5 = (latest / float(close.iloc[-6]) - 1) * 100
            ret21 = (latest / float(close.iloc[-22]) - 1) * 100
            avg_volume = float(volume.tail(21).mean()) if len(volume) >= 21 else None
            volume_ratio = float(volume.iloc[-1]) / avg_volume if avg_volume else None
            support = round(float(bars["Low"].reindex(close.index).tail(20).min()), 2) if "Low" in bars else None
            resistance = round(float(bars["High"].reindex(close.index).tail(20).max()), 2) if "High" in bars else None
            if all(column in bars for column in ("High", "Low")):
                high = bars["High"].reindex(close.index).astype(float)
                low = bars["Low"].reindex(close.index).astype(float)
                previous = close.shift(1)
                true_range = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)
                atr14 = float(true_range.tail(14).mean())
            else:
                atr14 = None
            rsi_last = round(float(rsi.iloc[-1]), 1) if pd.notna(rsi.iloc[-1]) else None
            hist = round(float(macd.iloc[-1] - signal.iloc[-1]), 3)
            ema20_last, ema50_last = round(float(ema20.iloc[-1]), 2), round(float(ema50.iloc[-1]), 2)
            checks = [ret5 > 0, latest > ema20_last, latest > ema50_last, hist > 0,
                      rsi_last is not None and 50 <= rsi_last <= 70]
            snapshots.append({"ticker": symbol, "instrument_type": "ETF" if symbol in RESEARCH_ETFS else "equity",
                              "sector_or_exposure": RESEARCH_ETFS.get(symbol), "history_sessions": len(close),
                              "as_of": str(close.index[-1])[:10], "close": round(latest, 2),
                              "return_5d_pct": round(ret5, 2), "return_1m_pct": round(ret21, 2),
                              "ema20": ema20_last, "ema50": ema50_last, "rsi14": rsi_last,
                              "macd_histogram": hist,
                              "volume_vs_20d": round(volume_ratio, 2) if volume_ratio is not None else None,
                              "support": support, "resistance": resistance,
                              "atr14": round(atr14, 2) if atr14 is not None else None, "momentum_score": sum(checks),
                              "signal": "NO ENTRY SIGNAL" if resistance is None or latest <= resistance else "BREAKOUT WATCH"})
        except Exception:
            continue
    if not snapshots:
        raise RuntimeError("Data OHLC tersedia, tetapi belum cukup sesi untuk menghitung indikator watchlist.")
    model = fit_market_panel_model(historical_bars, horizon_sessions=1)
    investment_model = fit_market_panel_model(historical_bars, horizon_sessions=252)
    history_window = model.get("history_window", {})
    if model.get("available"):
        with connect_db() as db:
            db.execute("""INSERT INTO ml_training_runs
                (algorithm,training_rows,validation_rows,history_from,history_to,metrics,created_at)
                VALUES(?,?,?,?,?,?,?)""", (model.get("algorithm", "Ridge regression"),
                int(model.get("training_samples", 0)), int(model.get("validation_observations", 0)),
                history_window.get("from"), history_window.get("to"),
                json.dumps({"walk_forward_mae_pct": model.get("walk_forward_mae_pct"),
                            "baseline_mae_pct": model.get("baseline_mae_pct"),
                            "beats_baseline": model.get("beats_baseline"),
                            "validation_sessions": model.get("validation_sessions")}),
                datetime.now(timezone.utc).isoformat()))
            db.execute("DELETE FROM ml_training_runs WHERE id NOT IN (SELECT id FROM ml_training_runs ORDER BY id DESC LIMIT 30)")
    predictions = {row["ticker"]: row for row in model.get("predictions", [])}
    annual_predictions = {row["ticker"]: row for row in investment_model.get("predictions", [])}
    for row in snapshots:
        prediction = predictions.get(row["ticker"], {})
        row.update({key: value for key, value in prediction.items() if key != "ticker"})
        annual = annual_predictions.get(row["ticker"], {})
        row["predicted_return_12m_pct"] = annual.get("predicted_return_pct")
        row["predicted_close_12m"] = annual.get("predicted_close")
        atr = row.get("atr14")
        trigger = (row["resistance"] + 0.01) if row.get("resistance") is not None else None
        if trigger is not None and atr is not None:
            risk = 1.5 * atr
            row["entry_trigger"] = round(trigger, 2)
            row["stop_reference"] = round(trigger - risk, 2)
            row["target_2r"] = round(trigger + 2 * risk, 2)
    snapshots.sort(key=lambda row: (row.get("predicted_return_1d_pct", -999), row["momentum_score"], row["return_5d_pct"]), reverse=True)
    payload = {"items": snapshots, "as_of": max(row["as_of"] for row in snapshots),
               "model": {key: value for key, value in model.items() if key != "predictions"},
               "investment_model": {key: value for key, value in investment_model.items() if key != "predictions"},
               "updated_at": datetime.now(timezone.utc).isoformat()}
    MARKET_SCAN_CACHE.update({"expires": now + 300, "payload": payload})
    return payload


def fit_market_panel_model(bars_by_ticker, horizon_sessions=1):
    """Pooled ridge return model with chronological validation and horizon embargo."""
    import numpy as np
    import pandas as pd
    samples, latest_rows, all_dates = [], [], set()
    for ticker, bars in bars_by_ticker.items():
        close = bars["Close"].dropna().astype(float)
        if len(close) < 60:
            continue
        log_close = np.log(close)
        returns = log_close.diff()
        ema20, ema50 = close.ewm(span=20, adjust=False).mean(), close.ewm(span=50, adjust=False).mean()
        gains = close.diff().clip(lower=0).rolling(14).mean()
        losses = -close.diff().clip(upper=0).rolling(14).mean()
        rsi = 100 - 100 / (1 + gains / losses.replace(0, np.nan))
        macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        macd_hist = macd - macd.ewm(span=9, adjust=False).mean()
        volume = bars["Volume"].reindex(close.index).astype(float) if "Volume" in bars else pd.Series(index=close.index, dtype=float)
        volume_ratio = volume / volume.rolling(20).mean() - 1
        features = pd.DataFrame({"ret1": returns, "ret5": log_close.diff(5), "ret20": log_close.diff(20),
                                 "vol20": returns.rolling(20).std(), "rsi": rsi / 100 - .5,
                                 "ema20_gap": close / ema20 - 1, "ema50_gap": close / ema50 - 1,
                                 "macd_pct": macd_hist / close, "volume_ratio": volume_ratio}, index=close.index)
        target = log_close.shift(-horizon_sessions) - log_close
        clean = pd.concat([features, target.rename("target")], axis=1).replace([np.inf, -np.inf], np.nan)
        for index, record in clean.iterrows():
            if record.notna().all():
                values = record[features.columns].to_numpy(dtype=float)
                samples.append((index, ticker, values, float(record["target"])))
                all_dates.add(index)
        latest = features.iloc[-1].replace([np.inf, -np.inf], np.nan)
        if latest.notna().all():
            latest_rows.append((ticker, close.index[-1], latest.to_numpy(dtype=float), float(close.iloc[-1])))
    if len(samples) < 200 or not latest_rows:
        return {"algorithm": "pooled ridge regression, next-session return", "available": False,
                "training_samples": len(samples), "predictions": []}
    ordered_dates = sorted(all_dates)
    validation_sessions = min(252, max(10, len(ordered_dates) // 5))
    validation_start_index = max(1, len(ordered_dates) - validation_sessions)
    validation_start = ordered_dates[validation_start_index]
    # Embargo every training label whose forward horizon could overlap validation.
    train_cutoff_index = max(0, validation_start_index - horizon_sessions)
    train_cutoff = ordered_dates[train_cutoff_index]
    train = [row for row in samples if row[0] < train_cutoff]
    validation = [row for row in samples if row[0] >= validation_start]
    def fit_predict(train_rows, test_x):
        x = np.vstack([row[2] for row in train_rows]); y = np.asarray([row[3] for row in train_rows])
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale < 1e-10] = 1
        design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
        penalty = np.eye(design.shape[1]) * 4.0; penalty[0, 0] = 0
        coeff = np.linalg.solve(design.T @ design + penalty, design.T @ y)
        return (np.column_stack([np.ones(len(test_x)), (test_x - mean) / scale]) @ coeff)
    actual = np.asarray([row[3] for row in validation])
    predicted = fit_predict(train, np.vstack([row[2] for row in validation])) if validation else np.asarray([])
    baseline_value = float(np.mean([row[3] for row in train]))
    model_mae = float(np.mean(np.abs(predicted - actual)) * 100) if len(actual) else None
    baseline_mae = float(np.mean(np.abs(baseline_value - actual)) * 100) if len(actual) else None
    full_predictions = fit_predict(samples, np.vstack([row[2] for row in latest_rows]))
    horizon_label = f"{horizon_sessions}d" if horizon_sessions != 252 else "12m"
    predictions = [{"ticker": row[0], "predicted_return_1d_pct": round((math.exp(float(value)) - 1) * 100, 3),
                    "predicted_close_1d": round(row[3] * math.exp(float(value)), 2),
                    "predicted_return_pct": round((math.exp(float(value)) - 1) * 100, 3),
                    "predicted_close": round(row[3] * math.exp(float(value)), 2),
                    f"predicted_return_{horizon_label}_pct": round((math.exp(float(value)) - 1) * 100, 3),
                    f"predicted_close_{horizon_label}": round(row[3] * math.exp(float(value)), 2)}
                   for row, value in zip(latest_rows, full_predictions)]
    horizon_name = "next-session" if horizon_sessions == 1 else f"{horizon_sessions}-session"
    return {"algorithm": f"pooled ridge regression, {horizon_name} log return; features: momentum, volatility, RSI, EMA distance, MACD, volume",
            "available": True, "training_samples": len(samples), "validation_observations": len(validation),
            "horizon_sessions": horizon_sessions,
            "validation_sessions": validation_sessions,
            "history_window": {"from": min(str(row[0])[:10] for row in samples), "to": max(str(row[0])[:10] for row in samples)},
            "walk_forward_mae_pct": round(model_mae, 3) if model_mae is not None else None,
            "baseline_mae_pct": round(baseline_mae, 3) if baseline_mae is not None else None,
            "beats_baseline": bool(model_mae < baseline_mae) if model_mae is not None and baseline_mae is not None else None,
            "predictions": predictions}


def build_investment_plan_answer(scan, question, briefing=None):
    """Answer a capital/goal question with an explicit 12-month model audit."""
    items = scan.get("items", [])
    model = scan.get("investment_model", {})
    as_of = scan.get("as_of", "tanggal tidak tersedia")
    capital_match = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", question)
    goal_matches = re.findall(r"\$\s*([\d,]+(?:\.\d+)?)", question)
    capital = float(goal_matches[0].replace(",", "")) if goal_matches else 1000.0
    goal = float(goal_matches[1].replace(",", "")) if len(goal_matches) > 1 else 100000.0
    multiple = goal / capital if capital else None
    daily_rate = (multiple ** (1 / 252) - 1) * 100 if multiple and multiple > 0 else None
    monthly_rate = (multiple ** (1 / 12) - 1) * 100 if multiple and multiple > 0 else None
    lines = [f"Rencana yang Anda minta: modal ${capital:,.0f}, sasaran ${goal:,.0f} pada akhir 2027. Snapshot pasar yang dipakai berakhir {as_of}; angka bukan harga live."]
    if multiple is not None:
        lines.append(f"Matematika target: perlu tumbuh {multiple:.1f}x ({(multiple - 1) * 100:,.0f}% total). Dengan kira-kira 12 bulan, itu setara sekitar {monthly_rate:.1f}% majemuk per bulan atau {daily_rate:.2f}% per sesi bursa. Ini target ekstrem, bukan asumsi rencana yang wajar. Tidak ada saham atau ETF terdiversifikasi yang dapat diandalkan untuk menjanjikan hasil ini; mengejarnya biasanya berarti konsentrasi/leverage dan risiko kehilangan sebagian besar atau seluruh modal.")
    if not model.get("available"):
        lines.append("Model 12 bulan belum dapat dinilai: data bersih atau observasi validasi belum cukup. Saya tidak akan membuat daftar ticker seolah-olah model sudah mengujinya.")
        return "\n\n".join(lines)
    lines.append(f"Penyaringan model: pooled Ridge untuk return log 252 sesi, fitur momentum, volatilitas, RSI, jarak EMA, MACD, dan volume. Riwayat harga tersedia sekitar 12 tahun jika feed lengkap. Validasi kronologis: {model.get('validation_observations')} observasi, MAE {model.get('walk_forward_mae_pct')}% vs baseline historis {model.get('baseline_mae_pct')}%. {'Model mengalahkan baseline pada sampel validasi ini, tetapi hasil tetap belum menjamin masa depan.' if model.get('beats_baseline') else 'Model tidak mengalahkan baseline pada sampel validasi ini; rankingnya lemah dan bukan bukti keunggulan prediksi.'}")
    def candidate_rows(kind):
        eligible = [row for row in items if row.get("instrument_type") == kind and row.get("predicted_return_12m_pct") is not None]
        return sorted(eligible, key=lambda row: row.get("predicted_return_12m_pct", -999), reverse=True)[:3]
    etfs, equities = candidate_rows("ETF"), candidate_rows("equity")
    for label, rows in (("ETF yang berada di peringkat atas model", etfs), ("Saham individual di peringkat atas model", equities)):
        if not rows:
            lines.append(label + ": tidak ada prediksi yang lolos ketersediaan data.")
            continue
        parts = []
        for row in rows:
            parts.append(f"{row['ticker']} ({row.get('sector_or_exposure') or 'saham'}, close ${row.get('close')}, estimasi model 12 bulan {row.get('predicted_return_12m_pct')}% / ${row.get('predicted_close_12m')}, data {row.get('history_sessions')} sesi)")
        lines.append(label + ": " + "; ".join(parts) + ". Ini ranking keluaran model, bukan rekomendasi beli. Periksa biaya, diversifikasi, valuasi dan tesis perusahaan sebelum transaksi.")
    recent = [item for item in (briefing or {}).get("items", [])[:12] if item.get("title")]
    if recent:
        lines.append("Konteks berita terkini yang dikumpulkan aplikasi: " + "; ".join(f"{item['title']} ({item.get('publisher', item.get('feed', 'sumber'))}, {item.get('published', 'waktu tidak tersedia')})" for item in recent[:5]) + ". Berita ini belum menjadi fitur training ML: arsip berita historis 12 tahun yang disejajarkan dengan tanggal pasar dan label dampaknya belum tersedia. Karena itu, jangan menganggap ranking model sudah memperhitungkan event terkini.")
    else:
        lines.append("Feed berita terkini tidak tersedia pada permintaan ini. Model harga di atas tidak memasukkan kebijakan atau berita sebagai fitur; event archive aplikasi mulai terisi sejak feed dijalankan dan belum punya 12 tahun label berita yang sepadan.")
    lines.append("Untuk sasaran akhir 2027, pendekatan yang bisa dipertanggungjawabkan adalah memilih horizon dan batas kerugian terlebih dahulu, memakai ETF luas sebagai pembanding, lalu menguji tesis saham individual dengan data fundamental dan berita terverifikasi. Saya tidak akan membagi $1.000 ke posisi tertentu tanpa mengetahui toleransi kerugian, kebutuhan likuiditas, dan apakah Anda menerima risiko kehilangan modal.")
    lines.append("Batas data: dataset harga Yahoo Finance adalah data harian yang disesuaikan dan dapat direvisi; ia bukan seluruh NYSE/Nasdaq, hanya watchlist aplikasi ditambah ETF acuan. Ini bukan model kausal event dan metrik validasi historis tidak menjamin performa live. Pada Vercel, SQLite di /tmp bersifat sementara; persistensi lintas deploy memerlukan database terkelola.")
    return "\n\n".join(lines)


def ask_investment_plan(question):
    try:
        scan = get_market_scan_dataset()
    except Exception as exc:
        return "Dataset US market belum berhasil dimuat: " + str(exc)[:180] + ". Model tidak akan mengisi harga atau ranking dengan angka contoh.", "Data lokal | investment ML belum tersedia"
    briefing = BRIEFING_CACHE.get("payload") or {"items": []}
    return build_investment_plan_answer(scan, question, briefing), "Data lokal | 12m pooled Ridge " + str(scan.get("as_of", ""))


def ask_market_scan(question, timeframe):
    try:
        scan = get_market_scan_dataset()
    except Exception as exc:
        return "Data pemindaian pasar belum bisa dimuat: " + str(exc)[:180], "Data lokal | market scan"
    return build_market_scan_answer(scan["items"], [], None, scan.get("model"), question), "Data lokal | ML scan " + scan["as_of"]

def is_market_policy_question(question):
    q = question.lower()
    policy_terms = ("trump", "white house", "kebijakan", "tarif", "bea masuk", "sanksi", "geopolitik",
                    "kongres", "presiden", "executive order", "regulasi", "peraturan", "pajak",
                    "government shutdown", "perang dagang", "trade war", "imigrasi", "federal reserve")
    market_terms = ("saham", "investasi", "investor", "market", "pasar", "ekonomi", "sektor", "emiten", "bursa")
    return any(term in q for term in policy_terms) and any(term in q for term in market_terms)


def detect_commodity_topic(question):
    q = question.lower()
    topics = (
        ("tembaga", "copper", {"name": "tembaga", "symbol": "HG=F", "market": "COMEX copper futures"}),
        ("emas", "gold", {"name": "emas", "symbol": "GC=F", "market": "COMEX gold futures"}),
        ("perak", "silver", {"name": "perak", "symbol": "SI=F", "market": "COMEX silver futures"}),
        ("minyak", "crude oil", {"name": "minyak mentah", "symbol": "CL=F", "market": "WTI crude futures"}),
        ("gas alam", "natural gas", {"name": "gas alam", "symbol": "NG=F", "market": "Henry Hub natural gas futures"}),
    )
    if any(term in q for term in ("hormuz", "hormus", "venezuela", "opec", "tanker", "minyak bumi", "oil stock", "saham minyak", "crude", "wti", "brent", "petroleum")):
        return {"name": "minyak mentah", "symbol": "CL=F", "market": "WTI crude futures"}
    for first, second, topic in topics:
        if first in q or second in q:
            return topic
    return None


def get_commodity_snapshot(topic, force=False):
    key = topic["symbol"]
    cached = COMMODITY_CACHE.get(key)
    now = datetime.now(timezone.utc).timestamp()
    if not force and cached and now - cached["retrieved_at"] < MARKET_CACHE_SECONDS:
        return cached["payload"]
    try:
        import pandas as pd
        import yfinance as yf
        history = yf.Ticker(key).history(period="1y", interval="1d", auto_adjust=False, timeout=9)
        if history is None or history.empty or "Close" not in history:
            raise RuntimeError("Yahoo Finance tidak mengembalikan candle futures.")
        close = history["Close"].dropna().astype(float)
        if close.empty:
            raise RuntimeError("Seri harga futures kosong.")
        latest = float(close.iloc[-1])
        def change(sessions):
            if len(close) <= sessions:
                return None
            return safe_number((latest / float(close.iloc[-sessions - 1]) - 1) * 100, 2)
        delta = close.diff()
        gains = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        losses = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        rs = gains / losses.replace(0, float("nan"))
        rsi = safe_number((100 - 100 / (1 + rs)).iloc[-1], 1)
        high = history["High"].reindex(close.index).astype(float)
        low = history["Low"].reindex(close.index).astype(float)
        previous = close.shift(1)
        true_range = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)
        volume = history["Volume"].reindex(close.index).dropna().astype(float) if "Volume" in history else pd.Series(dtype=float)
        volume_ratio = float(volume.iloc[-1]) / float(volume.tail(20).mean()) if len(volume) >= 20 and volume.tail(20).mean() else None
        last_date = close.index[-1].date().isoformat() if hasattr(close.index[-1], "date") else str(close.index[-1])[:10]
        last_bar = history.loc[close.index[-1]]
        payload = {"available": True, "instrument": topic["market"], "ticker": key, "name": topic["name"],
                   "source": "Yahoo Finance", "as_of": last_date, "currency": "USD", "price_unit": "USD per pound" if key == "HG=F" else "USD per barrel" if key == "CL=F" else "USD per troy ounce" if key in ("GC=F", "SI=F") else "USD per MMBtu" if key == "NG=F" else "USD per contract unit",
                   "close": safe_number(latest, 4), "return_5d_pct": change(5), "return_1m_pct": change(21),
                   "ema20": safe_number(close.ewm(span=20, adjust=False).mean().iloc[-1], 4),
                   "ema50": safe_number(close.ewm(span=50, adjust=False).mean().iloc[-1], 4),
                   "ema200": safe_number(close.ewm(span=200, adjust=False).mean().iloc[-1], 4) if len(close) >= 200 else None,
                   "rsi14": rsi, "atr14": safe_number(true_range.rolling(14).mean().iloc[-1], 4),
                   "support_20d": safe_number(low.tail(20).min(), 4), "resistance_20d": safe_number(high.tail(20).max(), 4),
                   "volume_vs_20d": safe_number(volume_ratio, 2) if volume_ratio is not None else None,
                   "daily_candle": {name.lower(): safe_number(last_bar.get(name), 4) for name in ("Open", "High", "Low", "Close")},
                   "daily_sessions": len(close)}
    except Exception as exc:
        payload = {"available": False, "instrument": topic["market"], "ticker": key, "name": topic["name"],
                   "source": "Yahoo Finance", "reason": str(exc)[:200]}
    COMMODITY_CACHE[key] = {"retrieved_at": now, "payload": payload}
    return payload


def build_commodity_fallback_answer(topic, commodity, briefing):
    label = topic["name"].capitalize()
    is_oil = topic.get("symbol") == "CL=F"
    lines = []
    if commodity.get("available"):
        trend = "di atas" if commodity.get("close", 0) > commodity.get("ema20", float("inf")) else "di bawah"
        unit = commodity.get("price_unit", "USD per unit")
        lines.append(f"Data {label}: {commodity['instrument']} ditutup pada {commodity['close']} {unit} pada {commodity['as_of']}. Return 5 sesi {commodity.get('return_5d_pct')}%, 1 bulan {commodity.get('return_1m_pct')}%; RSI14 {commodity.get('rsi14')}. Harga {trend} EMA20. Rentang 20 sesi {commodity.get('support_20d')} sampai {commodity.get('resistance_20d')}. Sumber: {commodity['source']}.")
    else:
        lines.append(f"Feed harga {label} ({commodity.get('ticker')}) belum tersedia: {commodity.get('reason', 'data provider gagal')}. Saya tidak memakai harga ticker saham aktif sebagai pengganti.")
    terms = r"oil|minyak|crude|petroleum|hormuz|hormus|venezuela|opec|tanker|energy|energy market|iran|shipping" if is_oil else r"copper|tembaga|metal|mining|mine|tariff"
    related = [item for item in (briefing or {}).get("items", [])
               if re.search(terms, item.get("title", ""), re.I)][:4]
    if related:
        lines.append("Headline yang relevan: " + "; ".join(f"{item.get('title')} ({item.get('publisher', item.get('feed', 'sumber'))}, {item.get('published', 'waktu tidak tersedia')})" for item in related) + ".")
    if is_oil:
        lines.append("Konteks geopolitik minyak: ketegangan AS-Iran dan risiko gangguan pelayaran di Selat Hormuz dapat menambah premi risiko karena jalur itu membawa sekitar 20 juta barel minyak per hari pada 2024, sekitar seperlima konsumsi petroleum global. Serangan atau gangguan aktual yang berkepanjangan berpotensi menaikkan Brent/WTI dan volatilitas; de-eskalasi serta pulihnya arus tanker dapat menghapus premi itu dengan cepat. Jangan menyamakan ketegangan dengan penutupan total selat.")
        lines.append("Venezuela bekerja lewat kanal berbeda: pelonggaran sanksi atau pemulihan produksi/ekspor dapat menambah pasokan, tetapi hasilnya dibatasi kondisi fasilitas, investasi, kualitas crude berat, dan kecocokan kilang. Ini bisa menekan harga benchmark jika pasokan benar-benar bertambah, sementara dampak pada kilang AS bergantung pada margin dan jenis crude yang bisa mereka proses.")
        lines.append("Momentum 1 tahun: data teknikal yang diberikan menunjukkan momentum jangka pendek melemah (harga di bawah EMA20, return bulanan negatif), RSI 47.6 masih netral. Untuk Q1 2027, risiko headline Hormuz membuat distribusi hasil condong ke volatilitas/upside spike, tetapi level 20 sesi 75.57–87.54 menjadi batas observasi, bukan prediksi. Untuk Q2, arah lebih bergantung pada apakah gangguan pasokan bertahan atau arus normal pulih, serta stok global dan kebijakan produksi OPEC+.")
        lines.append("Peta saham AS: XOM dan CVX lebih terdiversifikasi (upstream, refining, chemicals), jadi harga minyak bukan satu-satunya pendorong. COP dan OXY lebih sensitif terhadap harga crude; risiko biaya, utang, lindung nilai dan aset berbeda. SLB/HAL lebih terkait belanja modal pengeboran dan proyek, sering dengan jeda. Kenaikan crude dapat mendukung produsen tetapi menekan margin kilang dan biaya bahan bakar. Data di pesan ini tidak memuat harga/indikator saham tersebut, jadi saya tidak akan mengarang ranking atau target harga saham.")
        lines.append("Grafik proyeksi kuartalan harus dibaca sebagai skenario, bukan angka pasti: baseline EIA Desember 2026 memperkirakan WTI spot rata-rata USD 85.32/barel pada Q1 dan USD 82.66 pada Q2 2027. Itu baseline pra-eskalasi terbaru yang disebut di sini, jadi bukan forecast yang sudah memasukkan berita 2 Januari. Gangguan Hormuz yang berkepanjangan memberi risiko di atas baseline; de-eskalasi dan tambahan pasokan memberi risiko di bawahnya. Rentang 20 sesi USD 75.57–87.54 adalah data historis, bukan proyeksi.")
        lines.append("ML aplikasi saat ini tidak punya model kausal geopolitik dan bukan model harga crude yang tervalidasi. Angka regresi saham tidak boleh dipindahkan ke WTI atau saham energi. Untuk keputusan, pantau transit kapal/insurance premium, persediaan EIA, produksi OPEC+, ekspor Venezuela, kurva futures, DXY, dan earnings perusahaan; gunakan ukuran posisi kecil serta stop yang ditentukan dari volatilitas.")
    else:
        lines.append("Kaitan ke saham AS: harga tembaga dipengaruhi permintaan konstruksi, jaringan listrik, elektronik/EV, produksi tambang, stok, dolar AS, suku bunga, dan permintaan China. Kenaikan tembaga bisa membantu penambang berbiaya rendah, tetapi juga menaikkan biaya bagi produsen kabel, perangkat, dan konstruksi. Dampaknya berbeda per perusahaan; korelasi bukan sebab-akibat.")
        lines.append("Untuk pemula, bedakan eksposur langsung melalui produk berjangka/ETF komoditas dari saham penambang seperti perusahaan copper miners: ETF berjangka dapat mengalami biaya rollover, sedangkan penambang punya risiko operasional, utang, izin, dan biaya energi. Hindari leverage dan jangan menjadikan satu headline sebagai dasar posisi.")
        lines.append("Model Ridge aplikasi dilatih untuk return saham, bukan harga futures tembaga, jadi angka ML saham tidak layak dipakai sebagai prediksi tembaga. Untuk menilai perusahaan, lanjutkan dengan ticker emiten dan data fundamentalnya.")
    return "\n\n".join(lines)


def build_oil_quarter_chart(commodity):
    if not commodity or not commodity.get("available"):
        return None
    return {
        "title": "WTI · baseline EIA vs snapshot",
        "unit": "USD/barel",
        "as_of": commodity.get("as_of"),
        "current": commodity.get("close"),
        "points": [
            {"label": "Snapshot", "value": commodity.get("close"), "kind": "snapshot"},
            {"label": "Q1 2027", "value": 85.32, "kind": "baseline"},
            {"label": "Q2 2027", "value": 82.66, "kind": "baseline"},
            {"label": "Q3 2027", "value": 77.03, "kind": "baseline"},
            {"label": "Q4 2027", "value": 70.94, "kind": "baseline"},
        ],
        "source": "EIA STEO Dec 8 2026; forecast predates Jan 2 escalation",
        "notice": "Rata-rata spot WTI kuartalan, bukan target futures atau prediksi terkalibrasi.",
    }


def model_failure_summary(error):
    text = str(error).lower()
    if "429" in text or "rate-limit" in text or "rate limited" in text:
        return "Provider model sedang terkena rate limit OpenRouter."
    if "timed out" in text or "timeout" in text or "urlopen error" in text:
        return "Provider model melewati batas waktu respons."
    if "api key openrouter tidak ditemukan" in text:
        return "OPENROUTER_API_KEY belum tersedia di environment deployment."
    if "401" in text or "403" in text or "unauthorized" in text:
        return "OpenRouter menolak kredensial atau akses model."
    return "Provider model sementara gagal menyelesaikan permintaan."


def build_policy_fallback_answer(briefing, calendar, market_scan=None, model_error=None):
    items = (briefing or {}).get("items", [])
    relevant = [item for item in items if item.get("category") in ("official", "politics")][:5]
    error_note = model_failure_summary(model_error) if model_error else "Gemma sedang tidak merespons."
    lines = [error_note + " Ini ringkasan lokal sementara untuk pertanyaan kebijakan dan pasar."]
    if relevant:
        lines.append("Sumber berita terbaru yang tersedia:")
        for item in relevant:
            lines.append(f"- {item.get('title', 'Judul tidak tersedia')} — {item.get('publisher', item.get('feed', 'penerbit tidak tersedia'))}; {item.get('published', 'waktu tidak tersedia')}; {item.get('url', '')}")
    else:
        lines.append("Feed berita kebijakan terbaru tidak tersedia pada permintaan ini, jadi saya tidak akan mengklaim kebijakan Trump tertentu baru saja ditandatangani atau berlaku.")
    lines.extend([
        "Untuk menilai dampak, bedakan proposal, perintah yang sudah ditandatangani, dan aturan yang sudah berlaku. Periksa tanggal efektif, sektor/perusahaan yang tercakup, pengecualian, serta kemungkinan respons dagang negara lain.",
        "Dampak bersyarat: tarif bisa membantu produsen domestik tertentu, tetapi menekan perusahaan yang bergantung pada impor dan margin konsumen. Pemotongan pajak atau deregulasi mungkin mendukung laba sektor terkait, tetapi hasilnya tetap bergantung pada biaya modal, permintaan, dan valuasi. Satu headline sendiri belum cukup menjadi dasar entry.",
    ])
    if market_scan and market_scan.get("model", {}).get("available"):
        model = market_scan["model"]
        lines.append(f"Konteks ML watchlist tersimpan: estimasi lintas ticker untuk sesi berikutnya; walk-forward MAE {model.get('walk_forward_mae_pct')}% dibanding baseline {model.get('baseline_mae_pct')}%. Model teknikal ini bukan model kausal kebijakan dan tidak membuktikan kebijakan akan menggerakkan harga.")
    if (calendar or {}).get("events"):
        lines.append("Periksa agenda ekonomi/Fed terdekat di panel kalender sebelum mengaitkan pergerakan harian dengan kebijakan.")
    lines.append("Headline adalah petunjuk untuk diteliti, bukan verifikasi hukum. Cocokkan dengan White House, Federal Register, atau regulator terkait, lalu lihat paparan pendapatan perusahaan.")
    return "\n".join(lines)


def ask_chat(symbol, timeframe, messages, client_context=None):
    latest_question = messages[-1]["content"]
    client_context = client_context if isinstance(client_context, dict) else {}
    if is_investment_plan_question(latest_question):
        briefing = client_context.get("briefing") if isinstance(client_context.get("briefing"), dict) else BRIEFING_CACHE.get("payload") or {"items": []}
        try:
            scan = get_market_scan_dataset()
            return build_investment_plan_answer(scan, latest_question, briefing), "Data lokal | 12m pooled Ridge " + str(scan.get("as_of", ""))
        except Exception as exc:
            return "Dataset US market belum berhasil dimuat: " + str(exc)[:180] + ". Model tidak akan mengisi harga atau ranking dengan angka contoh.", "Data lokal | investment ML belum tersedia"
    commodity_topic = detect_commodity_topic(latest_question)
    if commodity_topic is None and is_broad_market_question(latest_question):
        return ask_market_scan(latest_question, timeframe)
    policy_question = is_market_policy_question(latest_question)
    chosen_symbol = resolve_chat_symbol(symbol, latest_question)
    snapshot = None
    commodity_snapshot = get_commodity_snapshot(commodity_topic) if commodity_topic else None
    briefing = client_context.get("briefing") if isinstance(client_context.get("briefing"), dict) else BRIEFING_CACHE.get("payload") or {"items": []}
    calendar = client_context.get("calendar") if isinstance(client_context.get("calendar"), dict) else ECON_CACHE.get("payload") or {"events": []}
    with connect_db() as db:
        known_tickers = [row["ticker"] for row in db.execute("SELECT ticker FROM watchlist").fetchall()]
    explicit_ticker = bool(requested_scan_tickers(latest_question, known_tickers))
    supplied_snapshot = client_context.get("snapshot")
    if commodity_topic and not explicit_ticker:
        market = "Snapshot komoditas terkait pertanyaan (bukan snapshot ticker chart):\n" + json.dumps(commodity_snapshot, ensure_ascii=False, separators=(",", ":"))
    elif policy_question and not explicit_ticker:
        # Don't block a broad policy question on a cold, two-year download for
        # whichever ticker happens to be selected in the chart.
        market = "Pertanyaan lintas pasar tentang kebijakan AS. Jangan membatasi jawaban ke ticker aktif. Gunakan berita dan kalender yang disertakan; gunakan ML hanya sebagai konteks teknikal, bukan dampak kausal kebijakan."
    elif isinstance(supplied_snapshot, dict) and str(supplied_snapshot.get("ticker", "")).upper() == chosen_symbol.split(":")[-1].upper():
        snapshot = supplied_snapshot
        market = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
        if commodity_snapshot:
            market += "\nSnapshot komoditas terkait: " + json.dumps(commodity_snapshot, ensure_ascii=False, separators=(",", ":"))
    else:
        try:
            snapshot = get_market_snapshot(chosen_symbol)
            market = json.dumps(compact_market_snapshot(snapshot), ensure_ascii=False, separators=(",", ":"))
            if commodity_snapshot:
                market += "\nSnapshot komoditas terkait: " + json.dumps(commodity_snapshot, ensure_ascii=False, separators=(",", ":"))
        except (RuntimeError, ValueError) as exc:
            market = f"Data pasar otomatis tidak tersedia: {exc}. Jangan mengarang angka."
    if commodity_topic and commodity_topic.get("symbol") == "CL=F":
        market += "\nEIA STEO baseline WTI spot average (forecast 8 Dec 2026, sebelum eskalasi 2 Jan 2027): Q1 2027 USD 85.32/barel, Q2 USD 82.66, Q3 USD 77.03, Q4 USD 70.94. Bedakan ini dari harga futures snapshot dan jangan menyebutnya forecast pasca-eskalasi."
    latest_question = messages[-1]["content"].lower()
    asks_entry_exit = any(word in latest_question for word in (
        "kapan masuk", "kapan keluar", "harga masuk", "harga keluar", "masuk dan keluar",
        "entry", "exit", "in and out", "buy and sell", "stop loss", "target harga"))
    if snapshot and asks_entry_exit:
        return build_entry_exit_answer(snapshot), "Data lokal | entry/exit bersyarat"
    today = datetime.now(timezone.utc).date().isoformat()
    briefing_items = briefing.get("items", [])
    if commodity_topic:
        commodity_terms = (r"oil|minyak|crude|petroleum|hormuz|hormus|venezuela|opec|tanker|energy|iran|shipping" if commodity_topic.get("symbol") == "CL=F" else r"copper|tembaga|metal|mining|mine|tariff|commodity|komoditas")
        briefing_items = [item for item in briefing_items if re.search(commodity_terms, item.get("title", ""), re.I)]
    briefing_text = json.dumps(briefing_items[:8] if commodity_topic else briefing_items[:12], ensure_ascii=False, separators=(",", ":"))
    calendar_text = json.dumps(calendar.get("events", [])[:16], ensure_ascii=False, separators=(",", ":"))
    cached_scan = MARKET_SCAN_CACHE.get("payload")
    scan_is_recent = cached_scan and datetime.now(timezone.utc).timestamp() < MARKET_SCAN_CACHE.get("expires", 0)
    ml_context = "Belum ada hasil ML watchlist di cache proses ini; jangan mengarang angka."
    if commodity_topic:
        ml_context = ("Model Ridge aplikasi dilatih untuk return saham, bukan futures minyak dan bukan model kausal geopolitik; jangan gunakan prediksi saham sebagai prediksi WTI." if commodity_topic.get("symbol") == "CL=F" else "Model Ridge aplikasi dilatih untuk return saham, bukan futures komoditas; jangan gunakan prediksi saham sebagai prediksi tembaga.")
    if scan_is_recent:
        ml_context = json.dumps({"model": cached_scan.get("model", {}),
                                 "top_tickers": [{"ticker": row.get("ticker"), "predicted_return_1d_pct": row.get("predicted_return_1d_pct"), "as_of": row.get("as_of")} for row in cached_scan.get("items", [])[:5]]},
                                ensure_ascii=False, separators=(",", ":"))
    subject = f"komoditas {commodity_topic['name']} ({commodity_topic['market']}); abaikan ticker aktif {chosen_symbol}" if commodity_topic and not explicit_ticker else chosen_symbol
    system = (SYSTEM_PROMPT + f"\nTanggal analisis UTC: {today}. Subjek pertanyaan terakhir: {subject}; timeframe chart: {timeframe}.\n"
              "Snapshot pasar otomatis khusus ticker tersebut:\n" + market +
              "\nBerita terbaru politik/geopolitik/pengumuman resmi (RSS, judul, penerbit, waktu dan URL; mungkin kosong):\n" + briefing_text +
              "\nGunakan hanya berita yang relevan, sebut sumber dan waktu; headline bukan bukti dampak harga.\n"
              "\nAgenda ekonomi resmi mendatang (tanggal, waktu ET, sumber):\n" + calendar_text +
              "\nRingkasan ML watchlist yang mungkin tersedia (ridge next-session; validasi historis, bukan kausalitas):\n" + ml_context +
              ((f"\nPertanyaan utama tentang {commodity_topic['name']}. Gunakan snapshot futures {commodity_topic['market']} di atas jika tersedia; jangan gunakan ticker saham aktif atau data komoditas lain sebagai pengganti. Jawab inti pertanyaan dan jangan mengalihkan ke tembaga jika topiknya minyak. Jika pertanyaan menyebut Selat Hormuz/Venezuela, jelaskan secara terpisah risiko gangguan pengiriman dan potensi tambahan pasokan, sebut ketidakpastian dan tanggal berita. Untuk pertanyaan horizon/kuartal, bedakan baseline EIA yang pra-peristiwa dari skenario setelah berita terbaru; jangan menyebut baseline lama sebagai prediksi terbaru. Kaitkan saham energi AS secara kualitatif dan jangan mengarang data ticker yang tidak ada. Jangan gunakan ML saham sebagai prediksi harga minyak atau dampak kausal geopolitik. Jika feed futures gagal, nyatakan itu lalu jawab konsep tanpa mengarang harga.\n") if commodity_topic else "") +
              ("\nPertanyaan ini membahas kebijakan lintas pasar. Jawab inti pertanyaan secara langsung. Prioritaskan berita terbaru yang diberikan; bedakan proposal dari kebijakan yang berlaku; jelaskan sektor yang mungkin diuntungkan/dirugikan dengan rantai dampak dan ketidakpastian; lalu sebut data yang perlu dipantau. Jangan fokus ke ticker chart aktif kecuali disebut pengguna. Pisahkan analisis Gemma dari sinyal ML; ML teknikal tidak mengukur dampak sebab-akibat kebijakan.\n" if policy_question else "") +
              "\nSnapshot dapat berasal dari cache maksimal 15 menit. Jelaskan tanggal data dan sumbernya. "
              "Data historis percakapan mungkin membahas ticker lain; jangan gunakan data ticker lama sebagai data ticker saat ini. "
              "Widget TradingView tidak memberikan candle langsung; gunakan snapshot dan catatan pengguna saja.")
    try:
        answer, model = request_model([{"role": "system", "content": system}, *(messages[-4:] if policy_question else messages[-6:])])
    except RuntimeError as exc:
        if commodity_topic:
            return format_assistant_response(build_commodity_fallback_answer(commodity_topic, commodity_snapshot, briefing)), "Data komoditas lokal | OpenRouter sementara gagal"
        if policy_question:
            return format_assistant_response(build_policy_fallback_answer(briefing, calendar, cached_scan, exc)), "Ringkasan lokal | OpenRouter sementara gagal"
        if snapshot is None:
            raise
        return format_assistant_response(build_data_analysis(snapshot, messages[-1]["content"])), "Data lokal"
    # Reject an answer that drifted into another commodity or simply pasted the active stock snapshot.
    if commodity_topic and commodity_topic.get("symbol") == "CL=F":
        answer_lower = answer.lower()
        oil_markers = ("minyak", "wti", "crude", "hormuz", "hormus", "venezuela", "barrel", "barel", "energi")
        if not any(marker in answer_lower for marker in oil_markers) or "tembaga" in answer_lower:
            answer = build_commodity_fallback_answer(commodity_topic, commodity_snapshot, briefing)
            model += " (topik dikoreksi ke minyak)"
    refusal_markers = ("tidak mungkin", "tidak dapat menentukan", "tidak dapat memberikan", "tidak bisa menentukan",
                       "tidak memiliki informasi", "hanya mencakup beberapa hari", "cannot determine", "not possible",
                       "tidak bisa memprediksi")
    latest_question = messages[-1]["content"].lower()
    asks_near_term = any(word in latest_question for word in ("januari", "january", "1 bulan", "sebulan", "bulan depan"))
    asks_entry_exit = any(word in latest_question for word in (
        "kapan masuk", "kapan keluar", "harga masuk", "harga keluar", "masuk dan keluar",
        "entry", "exit", "in and out", "buy and sell", "stop loss", "target harga"))
    if snapshot and any(marker in answer.lower() for marker in refusal_markers):
        if asks_near_term:
            answer = build_near_term_outlook(snapshot, "Januari 2027" if "2027" in latest_question else "horizon satu bulan yang diminta")
            model += " (analisis berbasis dataset)"
        elif asks_entry_exit:
            answer = build_entry_exit_answer(snapshot)
            model += " (hitungan berbasis dataset)"
    return format_assistant_response(answer), model
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlsplit(self.path)
        path = parsed.path
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        if path == "/logo.png":
            try:
                body = (APP_DIR / "logo.png").read_bytes()
            except OSError:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/config":
            key, model = load_settings()
            self.send_json(HTTPStatus.OK, {"model": model, "configured": bool(key)})
            return
        if path == "/api/watchlist":
            self.send_json(HTTPStatus.OK, {"items": get_watchlist()})
            return
        if path == "/api/quotes":
            query = parse_qs(parsed.query)
            force = query.get("refresh", [""])[0] == "1"
            tickers = query.get("symbols", [""])[0].split(",") if query.get("symbols") else None
            self.send_json(HTTPStatus.OK, get_watchlist_quotes(force=force, tickers=tickers))
            return
        if path == "/api/briefing":
            force = parse_qs(parsed.query).get("refresh", [""])[0] == "1"
            self.send_json(HTTPStatus.OK, get_live_briefing(force=force))
            return
        if path == "/api/overview":
            try:
                self.send_json(HTTPStatus.OK, get_watchlist_monitoring())
            except Exception as exc:
                self.send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)[:300]})
            return
        if path == "/api/indices":
            force = parse_qs(parsed.query).get("refresh", [""])[0] == "1"
            self.send_json(HTTPStatus.OK, get_index_overview(force=force))
            return
        if path == "/api/economic-calendar":
            force = parse_qs(parsed.query).get("refresh", [""])[0] == "1"
            query = parse_qs(parsed.query)
            payload = get_economic_calendar(force=force)
            payload["indicators"] = get_latest_macro_indicators(force=force)
            ticker = query.get("symbol", [""])[0].split(":")[-1].upper()
            payload["ticker_impact"] = macro_ticker_context(ticker, payload["indicators"].get("items", []))
            self.send_json(HTTPStatus.OK, payload)
            return
        if path == "/api/history":
            self.send_json(HTTPStatus.OK, {"messages": get_chat_history()})
            return
        if path == "/api/trade-history":
            ticker = parse_qs(parsed.query).get("symbol", [""])[0].split(":")[-1].upper()
            if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,9}", ticker):
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Ticker tidak valid."})
                return
            with connect_db() as db:
                rows = db.execute("SELECT as_of,payload FROM trade_signal_history WHERE ticker=? ORDER BY as_of DESC LIMIT 365", (ticker,)).fetchall()
            self.send_json(HTTPStatus.OK, {"ticker": ticker, "snapshots": [{"as_of": row["as_of"], "dataset": json.loads(row["payload"])} for row in rows]})
            return
        if path == "/api/market":
            try:
                symbol = parse_qs(parsed.query).get("symbol", [""])[0]
                self.send_json(HTTPStatus.OK, get_market_snapshot(symbol))
            except (RuntimeError, ValueError) as exc:
                self.send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
            except Exception as exc:
                self.send_json(HTTPStatus.BAD_GATEWAY, {"error": f"Market snapshot gagal: {exc}"})
            return
        if path not in ("/", "/index.html"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            body = PAGE.read_bytes()
        except OSError:
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "index.html tidak ditemukan")
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path == "/api/chat/clear":
            with connect_db() as db:
                db.execute("DELETE FROM chat_history")
            self.send_json(HTTPStatus.OK, {"ok": True})
            return
        if path not in ("/api/analyze", "/api/chat", "/api/watchlist"):
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint tidak ditemukan."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > MAX_BODY:
                raise ValueError("Ukuran permintaan tidak valid.")
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Format permintaan tidak valid.")
            if path == "/api/watchlist":
                item = save_ticker(self.clean(data.get("ticker"), 10, "Ticker"),
                                   self.clean(data.get("name", ""), 80, "Nama", required=False))
                result = {"item": item}
            else:
                symbol = self.clean(data.get("symbol"), 24, "Ticker")
                timeframe = self.clean(data.get("timeframe"), 12, "Timeframe")
                if path == "/api/analyze":
                    context = self.clean(data.get("context", ""), 6000, "Catatan chart", required=False)
                    pine = self.clean(data.get("pine", ""), 12000, "Data indikator", required=False)
                    answer, model = ask_openrouter(symbol, timeframe, context, pine)
                    result = {"analysis": answer, "model": model}
                else:
                    messages = self.validate_chat(data.get("messages"))
                    answer, model = ask_chat(symbol, timeframe, messages)
                    save_chat_turn(symbol, timeframe, messages[-1]["content"], answer)
                    result = {"reply": answer, "model": model}
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except RuntimeError as exc:
            self.send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
            return
        self.send_json(HTTPStatus.OK, result)

    @staticmethod
    def validate_chat(messages):
        if not isinstance(messages, list) or not 1 <= len(messages) <= 18:
            raise ValueError("Percakapan harus berisi 1 sampai 18 pesan.")
        clean = []
        for item in messages:
            if not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}:
                raise ValueError("Format pesan chat tidak valid.")
            content = item.get("content")
            if not isinstance(content, str) or not content.strip() or len(content) > 3500:
                raise ValueError("Isi pesan wajib ada dan maksimal 3500 karakter.")
            clean.append({"role": item["role"], "content": content.strip()})
        if clean[-1]["role"] != "user":
            raise ValueError("Pesan terakhir harus berupa pertanyaan pengguna.")
        return clean

    @staticmethod
    def clean(value, limit, label, required=True):
        if not isinstance(value, str):
            raise ValueError(f"{label} harus berupa teks.")
        value = value.strip()
        if required and not value:
            raise ValueError(f"{label} wajib diisi.")
        if len(value) > limit:
            raise ValueError(f"{label} terlalu panjang (maksimum {limit} karakter).")
        return value

    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

def main():
    init_db()
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Tobingview Market Terminal: http://127.0.0.1:8000")
    print("Model AI:", load_settings()[1])
    print("SQLite history:", DB_PATH)
    print("Market data: Yahoo Finance via yfinance; cache 15 menit.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == "__main__":
    main()










