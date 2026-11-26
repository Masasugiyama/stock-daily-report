import json
import os
import smtplib
from email.mime.text import MIMEText
from email.utils import formataddr
import pandas as pd
import yfinance as yf


def calc_rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return round(float(val), 1) if pd.notna(val) else float("nan")


def analyze_ticker(ticker: str, name: str) -> str:
    df = yf.download(ticker, period="6mo", interval="1d", progress=False, auto_adjust=True)
    if df.empty or len(df) < 26:
        return f"[{name} ({ticker})] データ取得失敗または不足"

    close = df["Close"].squeeze()
    volume = df["Volume"].squeeze()

    latest_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    pct_change = ((latest_close - prev_close) / prev_close) * 100

    ma25 = float(close.rolling(25).mean().iloc[-1])
    ma75_series = close.rolling(75).mean()
    ma75 = float(ma75_series.iloc[-1]) if pd.notna(ma75_series.iloc[-1]) else None

    diff_ma25 = ((latest_close - ma25) / ma25) * 100
    rsi14 = calc_rsi(close, 14)

    vol_latest = float(volume.iloc[-1])
    vol_avg20 = float(volume.rolling(20).mean().iloc[-1])
    vol_ratio = (vol_latest / vol_avg20) if vol_avg20 > 0 else 0.0

    ma75_str = f"{ma75:.2f}" if ma75 is not None else "N/A"
    return (
        f"■ {name} ({ticker})\n"
        f"  終値: {latest_close:.2f} ({pct_change:+.2f}%) | RSI(14): {rsi14}\n"
        f"  25日線: {ma25:.2f} (乖離 {diff_ma25:+.2f}%) | 75日線: {ma75_str}\n"
        f"  出来高倍率(対20日平均): {vol_ratio:.2f}x"
    )


def send_email(subject: str, body: str) -> None:
    smtp_host = os.environ["SMTP_HOST"]
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ["SMTP_USER"]
    smtp_password = os.environ["SMTP_PASSWORD"]
    to_addr = os.environ["NOTIFY_TO"]

    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = formataddr(("Stock Monitor", smtp_user))
    msg["To"] = to_addr

    with smtplib.SMTP(smtp_host, smtp_port) as server:
        server.starttls()
        server.login(smtp_user, smtp_password)
        server.send_message(msg)


def main() -> None:
    with open("watchlist.json", "r", encoding="utf-8") as f:
        watchlist = json.load(f)

    sections = [analyze_ticker(item["ticker"], item["name"]) for item in watchlist]
    body = "\n\n".join(sections)
    send_email("日次 株価・チャート指標レポート", body)


if __name__ == "__main__":
    main()
