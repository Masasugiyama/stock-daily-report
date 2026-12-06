import io
import json
import os
import re
import smtplib
import urllib.parse
import urllib.request
from email.header import Header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr

import feedparser
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

REPO_OWNER = "Masasugiyama"
REPO_NAME = "stock-daily-report"
BRANCH = "main"
CHARTS_DIR = "charts"
MARGIN_HISTORY_FILE = "margin_history.json"


def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def arrow(diff: float) -> str:
    if pd.isna(diff):
        return "→"
    if diff > 0.05:
        return "↗"
    if diff < -0.05:
        return "↘"
    return "→"


def judge_signal(
    close: float,
    ma25: float,
    ma75: float,
    rsi: float,
    margin_ratio: float | None = None,
    margin_diff_1d: float | None = None,
) -> tuple[str, str]:
    div25 = ((close - ma25) / ma25) * 100 if pd.notna(ma25) and ma25 else 0.0
    uptrend = pd.notna(ma25) and pd.notna(ma75) and (ma25 >= ma75)

    if (pd.notna(rsi) and rsi >= 70) or div25 >= 10.0:
        return "利確・警戒", "#c62828"

    # 信用倍率が極端に高い（例: 10倍超）または直近で大きく悪化している場合は慎重判定
    heavy_margin = (margin_ratio is not None and margin_ratio >= 10.0) or (
        margin_diff_1d is not None and margin_diff_1d >= 1.5
    )

    if uptrend and pd.notna(rsi) and rsi <= 45 and -3.0 <= div25 <= 1.5 and not heavy_margin:
        return "押し目買い検討", "#1565c0"
    if uptrend:
        return "ホールド（上昇基調）", "#2e7d32"
    return "様子見（調整・トレンド確認）", "#6a1b9a"


def pct_change_lookback(close_series: pd.Series, days: int) -> str:
    if len(close_series) <= days:
        return "N/A"
    prev_val = float(close_series.iloc[-(days + 1)])
    curr_val = float(close_series.iloc[-1])
    if prev_val == 0:
        return "N/A"
    pct = ((curr_val - prev_val) / prev_val) * 100
    return f"{pct:+.2f}%"


def _parse_num(text: str) -> float | None:
    cleaned = text.replace(",", "").replace("倍", "").replace("株", "").strip()
    try:
        val = float(cleaned)
        return val if np.isfinite(val) else None
    except ValueError:
        return None


def fetch_margin_ratio_kabutan(code: str) -> float | None:
    """株探の銘柄ページから信用倍率を取得する（取得不可時はNone）。"""
    url = f"https://kabutan.jp/stock/?code={urllib.parse.quote(code)}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None

    # 「信用倍率」付近の数値パターンを抽出
    patterns = [
        r"信用倍率[^0-9\-]*([0-9]+(?:\.[0-9]+)?)\s*倍",
        r"信用倍率.*?<td[^>]*>\s*([0-9]+(?:\.[0-9]+)?)",
    ]
    for pat in patterns:
        m = re.search(pat, html, flags=re.S)
        if m:
            val = _parse_num(m.group(1))
            if val is not None and 0 < val < 500:
                return val
    return None


def load_margin_history() -> dict[str, list[dict]]:
    if not os.path.exists(MARGIN_HISTORY_FILE):
        return {}
    try:
        with open(MARGIN_HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_margin_history(history: dict[str, list[dict]]) -> None:
    with open(MARGIN_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def update_and_format_margin(
    history: dict[str, list[dict]], ticker: str, code: str, trade_date: str
) -> tuple[str, float | None, float | None]:
    """日次の信用倍率履歴を更新し、表示文字列・現在値・前日差を返す。"""
    entries = history.get(ticker, [])
    fetched = fetch_margin_ratio_kabutan(code)

    if fetched is not None:
        if entries and entries[-1].get("date") == trade_date:
            entries[-1]["ratio"] = fetched
        else:
            entries.append({"date": trade_date, "ratio": fetched})
        # 直近30件まで保持
        entries = entries[-30:]
        history[ticker] = entries

    if not entries:
        return "信用倍率: N/A（取得対象外/取得待ち）", None, None

    latest_val = float(entries[-1]["ratio"])
    diff_1d_str = "前日比 N/A"
    diff_1d_num: float | None = None
    if len(entries) >= 2:
        prev_1d = float(entries[-2]["ratio"])
        diff_1d_num = latest_val - prev_1d
        diff_1d_str = f"前日比 {diff_1d_num:+.2f}倍 {arrow(diff_1d_num)}"

    diff_1w_str = "1週前比 N/A"
    if len(entries) >= 6:
        prev_1w = float(entries[-6]["ratio"])
        diff_1w_num = latest_val - prev_1w
        diff_1w_str = f"1週前比 {diff_1w_num:+.2f}倍 {arrow(diff_1w_num)}"

    text = f"信用倍率: <b>{latest_val:.2f}倍</b>（{diff_1d_str} / {diff_1w_str}）"
    return text, latest_val, diff_1d_num


def fetch_news(name: str, code: str, limit: int = 3) -> list[dict]:
    query = urllib.parse.quote(f"{name} OR {code}")
    url = f"https://news.google.com/rss/search?q={query}&hl=ja&gl=JP&ceid=JP:ja"
    feed = feedparser.parse(url)
    items = []
    for entry in feed.entries[:limit]:
        items.append({
            "title": entry.get("title", "タイトルなし"),
            "link": entry.get("link", ""),
            "published": entry.get("published", "")[:16],
        })
    return items


def safe_filename(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", ticker) + ".png"


def make_chart_png(ticker: str, name: str, df: pd.DataFrame) -> bytes:
    sub = df.tail(60).copy()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.2, 4.4), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    ax1.plot(sub.index, sub["Close"], label="Close", linewidth=1.8, color="#111827")
    ax1.plot(sub.index, sub["MA25"], label="MA25", linewidth=1.2, linestyle="--", color="#2563eb")
    ax1.plot(sub.index, sub["MA75"], label="MA75", linewidth=1.2, linestyle=":", color="#d97706")
    ax1.set_title(f"{name} ({ticker}) - 60D Trend & RSI", fontsize=10)
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.plot(sub.index, sub["RSI"], label="RSI(14)", linewidth=1.3, color="#7c3aed")
    ax2.axhline(70, color="#dc2626", linestyle="--", linewidth=0.8, alpha=0.7)
    ax2.axhline(30, color="#059669", linestyle="--", linewidth=0.8, alpha=0.7)
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)

    fig.autofmt_xdate()
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def build_report() -> str:
    os.makedirs(CHARTS_DIR, exist_ok=True)
    margin_history = load_margin_history()

    with open("watchlist.json", "r", encoding="utf-8") as f:
        watchlist = json.load(f)

    sections_html = []

    for item in watchlist:
        ticker = item["ticker"]
        code = item.get("code", ticker.replace(".T", ""))
        name = item.get("name", ticker)

        df = yf.download(ticker, period="6mo", interval="1d", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        if df.empty or len(df) < 30:
            sections_html.append(f"<p><b>{name} ({ticker})</b>: データ取得に失敗しました。</p>")
            continue

        close = df["Close"].dropna()
        vol = df["Volume"].dropna()
        trade_date = str(close.index[-1])[:10]

        ma25 = close.rolling(25).mean()
        ma75 = close.rolling(75).mean()
        rsi = calc_rsi(close, 14)
        div25 = ((close - ma25) / ma25) * 100
        vol_ratio = vol / vol.rolling(20).mean()

        df["MA25"] = ma25
        df["MA75"] = ma75
        df["RSI"] = rsi

        last_close = float(close.iloc[-1])
        prev_close = float(close.iloc[-2])
        day_pct = ((last_close - prev_close) / prev_close) * 100
        w1_pct = pct_change_lookback(close, 5)
        m1_pct = pct_change_lookback(close, 21)

        last_rsi = float(rsi.iloc[-1])
        rsi_diff = float(rsi.iloc[-1] - rsi.iloc[-2])

        last_div25 = float(div25.iloc[-1])
        div_diff = float(div25.iloc[-1] - div25.iloc[-2])

        last_ma25 = float(ma25.iloc[-1])
        last_ma75 = float(ma75.iloc[-1])
        last_vol_x = float(vol_ratio.iloc[-1]) if pd.notna(vol_ratio.iloc[-1]) else 0.0

        margin_html, margin_val, margin_diff_1d = update_and_format_margin(
            margin_history, ticker, code, trade_date
        )
        sig_label, sig_color = judge_signal(
            last_close, last_ma25, last_ma75, last_rsi, margin_val, margin_diff_1d
        )

        filename = safe_filename(ticker)
        filepath = os.path.join(CHARTS_DIR, filename)
        png_bytes = make_chart_png(ticker, name, df)
        with open(filepath, "wb") as img_f:
            img_f.write(png_bytes)

        chart_url = f"https://raw.githubusercontent.com/{REPO_OWNER}/{REPO_NAME}/{BRANCH}/{CHARTS_DIR}/{filename}"

        news_items = fetch_news(name, code, limit=3)
        news_html = "".join(
            f"<li><a href='{n['link']}'>{n['title']}</a> <small>({n['published']})</small></li>"
            for n in news_items
        ) or "<li>直近ニュースなし</li>"

        card_html = f"""
        <div style="border:1px solid #d1d5db;border-radius:8px;padding:14px;margin-bottom:18px;font-family:sans-serif;">
          <div style="margin-bottom:8px;">
            <span style="font-size:16px;font-weight:bold;">■ {name} ({ticker})</span>
            <span style="background:{sig_color};color:#fff;padding:3px 10px;border-radius:12px;font-size:12px;font-weight:bold;margin-left:8px;">
              {sig_label}
            </span>
          </div>
          <p style="margin:4px 0;font-size:14px;">
            <b>終値: {last_close:,.2f}</b>（前日比: <b>{day_pct:+.2f}%</b> / 1週比: <b>{w1_pct}</b> / 1か月比: <b>{m1_pct}</b>）
          </p>
          <p style="margin:4px 0;font-size:13px;color:#374151;">
            RSI(14): <b>{last_rsi:.1f}</b> {arrow(rsi_diff)}（前日差 {rsi_diff:+.1f}）｜
            25日線乖離: <b>{last_div25:+.2f}%</b> {arrow(div_diff)}（25日線 {last_ma25:,.1f} / 75日線 {last_ma75:,.1f}）｜
            出来高倍率: <b>{last_vol_x:.2f}x</b>
          </p>
          <p style="margin:4px 0;font-size:13px;color:#1f2937;background:#f3f4f6;padding:6px 10px;border-radius:6px;">
            {margin_html}
          </p>
          <div style="margin:12px 0;">
            <img src="{chart_url}" alt="{name} chart" width="640" style="display:block;max-width:100%;height:auto;border-radius:4px;" />
          </div>
          <div style="font-size:12px;color:#374151;">
            <b>最新ニュース・IR関連（GoogleニュースRSS）</b>
            <ul style="margin:4px 0 0 18px;padding:0;">{news_html}</ul>
          </div>
        </div>
        """
        sections_html.append(card_html)

    save_margin_history(margin_history)

    html_body = f"""<!DOCTYPE html>
<html>
  <body style="margin:0;padding:12px;background:#ffffff;color:#111827;">
    <h2 style="font-family:sans-serif;margin-top:0;">日次 株価・チャート・ニュースレポート</h2>
    {"".join(sections_html)}
  </body>
</html>
"""
    return html_body


def send_email(subject: str, html_body: str) -> None:
    host = os.environ["SMTP_HOST"]
    port = int(os.environ.get("SMTP_PORT", "587"))
    user = os.environ["SMTP_USER"]
    password = os.environ["SMTP_PASSWORD"]
    to_addr = os.environ["NOTIFY_TO"]

    msg = MIMEMultipart("alternative")
    msg["Subject"] = Header(subject, "utf-8")
    msg["From"] = formataddr((str(Header("日次株価レポート", "utf-8")), user))
    msg["To"] = to_addr

    msg.attach(MIMEText("HTMLメールを表示できる環境でご確認ください。", "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP(host, port, timeout=30) as server:
        server.starttls()
        server.login(user, password)
        server.send_message(msg)


def main() -> None:
    html_body = build_report()
    send_email("日次 株価・チャート・ニュースレポート", html_body)


if __name__ == "__main__":
    main()
