import datetime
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


def arrow(diff: float | None, threshold: float = 0.01) -> str:
    if diff is None or pd.isna(diff):
        return "→"
    if diff > threshold:
        return "↗"
    if diff < -threshold:
        return "↘"
    return "→"


def judge_signal(
    close: float,
    ma25: float,
    ma75: float,
    rsi: float,
    margin_ratio: float | None = None,
    margin_diff_prev: float | None = None,
) -> tuple[str, str]:
    div25 = ((close - ma25) / ma25) * 100 if pd.notna(ma25) and ma25 else 0.0
    uptrend = pd.notna(ma25) and pd.notna(ma75) and (ma25 >= ma75)

    if (pd.notna(rsi) and rsi >= 70) or div25 >= 10.0:
        return "利確・警戒", "#c62828"

    # 信用倍率が極端に高い（例: 20倍超）または前回比で大きく悪化している場合は慎重判定
    heavy_margin = (margin_ratio is not None and margin_ratio >= 20.0) or (
        margin_diff_prev is not None and margin_diff_prev >= 5.0
    )

    if uptrend and pd.notna(rsi) and rsi <= 45 and -3.0 <= div25 <= 1.5 and not heavy_margin:
        return "押し目買い検討", "#1565c0"
    if uptrend:
        return "ホールド（上昇基調）", "#2e7d32"
    return "様子見（調整・トレンド確認）", "#6a1b9a"


def pct_change_lookback(close_series: pd.Series, days: int) -> str:
    if len(close_series) <= days:
        return "—"
    prev_val = float(close_series.iloc[-(days + 1)])
    curr_val = float(close_series.iloc[-1])
    if prev_val == 0:
        return "—"
    pct = ((curr_val - prev_val) / prev_val) * 100
    return f"{pct:+.2f}%"


def _parse_float(text: str) -> float | None:
    cleaned = text.replace(",", "").replace("倍", "").replace("千株", "").strip()
    try:
        val = float(cleaned)
        return val if np.isfinite(val) else None
    except ValueError:
        return None


def _resolve_ref_date(mm_dd: str, ref_year: int | None = None) -> str:
    """MM/DD 文字列から YYYY-MM-DD を推定する（未来日になりすぎる場合は前年扱い）。"""
    today = datetime.date.today()
    year = ref_year or today.year
    try:
        month, day = map(int, mm_dd.split("/"))
        candidate = datetime.date(year, month, day)
        if ref_year is None and (candidate - today).days > 30:
            candidate = datetime.date(year - 1, month, day)
        return candidate.isoformat()
    except Exception:
        return today.isoformat()


def fetch_margin_table_kabutan(code: str) -> list[dict]:
    """
    株探の銘柄ページから週次信用残テーブル（日付・売り残・買い残・倍率）を抽出し、
    基準日昇順のリストで返す。
    各要素: {"ref_date": "2026-11-27", "label": "11/27", "sell": 3566.2, "buy": 49008.9, "ratio": 13.74}
    """
    url = f"https://kabutan.jp/stock/?code={urllib.parse.quote(code)}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return []

    # テーブル行単位で MM/DD と3つの数値（売り残・買い残・倍率）を抽出
    rows: list[dict] = []
    tr_matches = re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S | re.I)

    for tr in tr_matches:
        cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, flags=re.S | re.I)
        cleaned_cells = [re.sub(r"<[^>]+>", "", c).strip() for c in cells]
        cleaned_cells = [re.sub(r"\s+", " ", c) for c in cleaned_cells if c != ""]

        if len(cleaned_cells) < 4:
            continue

        date_match = re.fullmatch(r"(\d{1,2}/\d{1,2})", cleaned_cells[0])
        if not date_match:
            continue

        mm_dd = date_match.group(1)
        sell_val = _parse_float(cleaned_cells[1])
        buy_val = _parse_float(cleaned_cells[2])
        ratio_val = _parse_float(cleaned_cells[3])

        if ratio_val is not None and ratio_val > 0:
            ref_date = _resolve_ref_date(mm_dd)
            rows.append(
                {
                    "ref_date": ref_date,
                    "label": mm_dd,
                    "sell": sell_val,
                    "buy": buy_val,
                    "ratio": ratio_val,
                }
            )

    # 重複基準日を除去して日付昇順に整列
    dedup: dict[str, dict] = {}
    for r in rows:
        dedup[r["ref_date"]] = r

    sorted_rows = [dedup[k] for k in sorted(dedup.keys())]
    return sorted_rows


def load_margin_history() -> dict[str, dict]:
    """
    margin_history.json の構造:
    {
      "4519.T": {
        "weekly": [{"ref_date": "...", "label": "11/27", "sell": ..., "buy": ..., "ratio": ...}],
        "daily_checks": [{"checked_date": "2026-12-06", "ref_date": "2026-11-27", "ratio": 13.74}]
      }
    }
    """
    if not os.path.exists(MARGIN_HISTORY_FILE):
        return {}
    try:
        with open(MARGIN_HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_margin_history(history: dict[str, dict]) -> None:
    with open(MARGIN_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def _format_diff(curr: float | None, prev: float | None, prefix: str) -> tuple[str, float | None]:
    if curr is None or prev is None:
        return f"{prefix} —", None
    diff = curr - prev
    return f"{prefix} {diff:+.2f} {arrow(diff)}", diff


def update_and_format_margin(
    history: dict[str, dict], ticker: str, code: str, run_date: str
) -> tuple[str, float | None, float | None]:
    record = history.get(ticker)
    if not isinstance(record, dict):
        record = {"weekly": [], "daily_checks": []}

    weekly_map: dict[str, dict] = {
        item["ref_date"]: item for item in record.get("weekly", []) if isinstance(item, dict) and "ref_date" in item
    }

    fetched_rows = fetch_margin_table_kabutan(code)
    for row in fetched_rows:
        weekly_map[row["ref_date"]] = row

    weekly_list = [weekly_map[k] for k in sorted(weekly_map.keys())][-24:]

    daily_checks: list[dict] = [
        item for item in record.get("daily_checks", []) if isinstance(item, dict) and "checked_date" in item
    ]

    if weekly_list:
        latest_week = weekly_list[-1]
        latest_ratio = float(latest_week["ratio"])
        ref_date_str = latest_week.get("label") or latest_week["ref_date"][5:].replace("-", "/")

        if daily_checks and daily_checks[-1]["checked_date"] == run_date:
            daily_checks[-1] = {
                "checked_date": run_date,
                "ref_date": latest_week["ref_date"],
                "ratio": latest_ratio,
            }
        else:
            daily_checks.append(
                {
                    "checked_date": run_date,
                    "ref_date": latest_week["ref_date"],
                    "ratio": latest_ratio,
                }
            )
        daily_checks = daily_checks[-30:]

        record["weekly"] = weekly_list
        record["daily_checks"] = daily_checks
        history[ticker] = record

        # 1. 前日比（直近の日次チェック履歴と比較）
        if len(daily_checks) >= 2:
            prev_1d_ratio = float(daily_checks[-2]["ratio"])
            d1_str, _ = _format_diff(latest_ratio, prev_1d_ratio, "前日比")
        else:
            d1_str, _ = "前日比 —", None

        # 2. 前回比（週次データの1つ前と比較）
        if len(weekly_list) >= 2:
            prev_week_ratio = float(weekly_list[-2]["ratio"])
            prev_str, diff_prev = _format_diff(latest_ratio, prev_week_ratio, "前回比")
        else:
            prev_str, diff_prev = "前回比 —", None

        # 3. 1か月前比（基準日が約25〜35日前、または4〜5週前の週次データと比較）
        latest_dt = datetime.date.fromisoformat(latest_week["ref_date"])
        month_candidate = None
        for item in reversed(weekly_list[:-1]):
            item_dt = datetime.date.fromisoformat(item["ref_date"])
            if (latest_dt - item_dt).days >= 25:
                month_candidate = item
                break
        if month_candidate is None and len(weekly_list) >= 5:
            month_candidate = weekly_list[-5]

        if month_candidate is not None:
            m1_str, _ = _format_diff(latest_ratio, float(month_candidate["ratio"]), "1か月前比")
        else:
            m1_str = "1か月前比 —"

        sell_val = latest_week.get("sell")
        buy_val = latest_week.get("buy")
        残高_parts = []
        if sell_val is not None:
            残高_parts.append(f"売り残 {sell_val:,.1f}千株")
        if buy_val is not None:
            残高_parts.append(f"買い残 {buy_val:,.1f}千株")
        残高_text = f"（{' / '.join(残高_parts)}）" if 残高_parts else ""

        html_text = (
            f"信用倍率: <b>{latest_ratio:.2f}倍</b> "
            f"<small>[基準日: {ref_date_str}]</small>{残高_text} ｜ "
            f"{d1_str} / {prev_str} / {m1_str}"
        )
        return html_text, latest_ratio, diff_prev

    # まだデータが取得できていない場合も N/A ではなく準備中表記にする
    record["weekly"] = weekly_list
    record["daily_checks"] = daily_checks
    history[ticker] = record
    return "信用倍率: 集計中（前日比 — / 前回比 — / 1か月前比 —）", None, None


def fetch_news(name: str, code: str, limit: int = 3) -> list[dict]:
    query = urllib.parse.quote(f"{name} OR {code}")
    url = f"https://news.google.com/rss/search?q={query}&hl=ja&gl=JP&ceid=JP:ja"
    feed = feedparser.parse(url)
    items = []
    for entry in feed.entries[:limit]:
        items.append(
            {
                "title": entry.get("title", "タイトルなし"),
                "link": entry.get("link", ""),
                "published": entry.get("published", "")[:16],
            }
        )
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
    run_date = datetime.date.today().isoformat()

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

        margin_html, margin_val, margin_diff_prev = update_and_format_margin(
            margin_history, ticker, code, run_date
        )
        sig_label, sig_color = judge_signal(
            last_close, last_ma25, last_ma75, last_rsi, margin_val, margin_diff_prev
        )

        filename = safe_filename(ticker)
        filepath = os.path.join(CHARTS_DIR, filename)
        png_bytes = make_chart_png(ticker, name, df)
        with open(filepath, "wb") as img_f:
            img_f.write(png_bytes)

        chart_url = (
            f"https://raw.githubusercontent.com/{REPO_OWNER}/{REPO_NAME}/{BRANCH}/{CHARTS_DIR}/{filename}"
        )

        news_items = fetch_news(name, code, limit=3)
        news_html = (
            "".join(
                f"<li><a href='{n['link']}'>{n['title']}</a> <small>({n['published']})</small></li>"
                for n in news_items
            )
            or "<li>直近ニュースなし</li>"
        )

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
