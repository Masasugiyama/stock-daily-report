import datetime
import email.utils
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
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import yfinance as yf

REPO_OWNER = "Masasugiyama"
REPO_NAME = "stock-daily-report"
BRANCH = "main"
CHARTS_DIR = "charts"
EARNINGS_SCHEDULE_FILE = "earnings_schedule.json"
TDNET_BASE_URL = "https://www.release.tdnet.info/inbs"
LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"
EARNINGS_ALERT_DAYS = 7
LINE_MAX_CHARS = 4800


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


def format_rsi_html(rsi_val: float, rsi_diff: float | None = None, compact: bool = False) -> str:
    """RSI(14) が 70超なら濃い赤字、30未満なら濃い青字で返す。"""
    if pd.isna(rsi_val):
        return "<b>—</b>"

    if rsi_val > 70.0:
        color = "#991b1b"  # 濃い赤（買われすぎ・警戒）
    elif rsi_val < 30.0:
        color = "#1e3a8a"  # 濃い青（売られすぎ・反発警戒）
    else:
        color = "#111827"  # 通常

    if compact:
        return f"<span style='color:{color};font-weight:bold;'>RSI {rsi_val:.0f}</span>"

    diff_txt = "" if rsi_diff is None or pd.isna(rsi_diff) else f" {arrow(rsi_diff)}（前日差 {rsi_diff:+.1f}）"
    return f"<span style='color:{color};font-weight:bold;'>{rsi_val:.1f}</span>{diff_txt}"


def judge_signal(close: float, ma25: float, ma75: float, rsi: float) -> tuple[str, str]:
    div25 = ((close - ma25) / ma25) * 100 if pd.notna(ma25) and ma25 else 0.0
    uptrend = pd.notna(ma25) and pd.notna(ma75) and (ma25 >= ma75)

    if (pd.notna(rsi) and rsi >= 70) or div25 >= 10.0:
        return "利確・警戒", "#c62828"
    if uptrend and pd.notna(rsi) and rsi <= 45 and -3.0 <= div25 <= 1.5:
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


def load_earnings_schedule() -> dict[str, dict]:
    """任意の手動/半自動スケジュール（earnings_schedule.json）を読み込む。"""
    if not os.path.exists(EARNINGS_SCHEDULE_FILE):
        return {}
    try:
        with open(EARNINGS_SCHEDULE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {
                str(k).replace(".T", "").strip(): v
                for k, v in data.items()
                if isinstance(v, dict)
            }
    except Exception:
        pass
    return {}


def _format_dt_value(val) -> tuple[str, str]:
    """日付・日時オブジェクトから (YYYY-MM-DD, HH:MM or '') を抽出する。"""
    if val is None:
        return "", ""
    if isinstance(val, (list, tuple)) and val:
        val = val[0]
    try:
        ts = pd.Timestamp(val)
        if pd.isna(ts):
            return "", ""
        date_str = ts.strftime("%Y-%m-%d")
        time_str = ""
        if getattr(ts, "hour", 0) != 0 or getattr(ts, "minute", 0) != 0:
            time_str = ts.strftime("%H:%M")
        return date_str, time_str
    except Exception:
        s = str(val).strip()
        return s[:10], ""


def get_earnings_alert(date_str: str, alert_days: int = EARNINGS_ALERT_DAYS) -> dict:
    """JST基準で決算発表までの日数を算出し、接近アラート情報を返す。"""
    if not date_str:
        return {"is_approaching": False, "days_left": None, "badge": ""}
    try:
        target_date = datetime.date.fromisoformat(date_str[:10])
    except ValueError:
        return {"is_approaching": False, "days_left": None, "badge": ""}

    jst = datetime.timezone(datetime.timedelta(hours=9))
    today = datetime.datetime.now(jst).date()
    days_left = (target_date - today).days

    if 0 <= days_left <= alert_days:
        badge = "⚠️決算接近(当日)" if days_left == 0 else f"⚠️決算接近(あと{days_left}日)"
        return {"is_approaching": True, "days_left": days_left, "badge": badge}
    return {"is_approaching": False, "days_left": days_left, "badge": ""}


def fetch_earnings_info(
    ticker: str,
    code: str,
    schedule_map: dict[str, dict],
    disclosures: list[dict],
) -> dict:
    """
    決算発表日・時刻を返す。
    優先順位:
1. earnings_schedule.json の登録値
2. yfinance Ticker.calendar
3. TDnetの決算短信開示（実績・当日/前営業日）
    """
    manual = schedule_map.get(code) or schedule_map.get(ticker) or {}
    date_str = str(manual.get("date", "")).strip()
    time_str = str(manual.get("time", "")).strip()
    source = "manual" if (date_str or time_str) else ""

    if not date_str:
        try:
            tk = yf.Ticker(ticker)
            cal = tk.calendar
            if isinstance(cal, dict):
                raw_dates = cal.get("Earnings Date") or cal.get("earningsDate")
                d_s, t_s = _format_dt_value(raw_dates)
                if d_s:
                    date_str = d_s
                    if not time_str and t_s:
                        time_str = t_s
                    source = "yfinance"
            elif isinstance(cal, pd.DataFrame) and not cal.empty:
                if "Earnings Date" in cal.index:
                    d_s, t_s = _format_dt_value(cal.loc["Earnings Date"].iloc[0])
                    if d_s:
                        date_str = d_s
                        if not time_str and t_s:
                            time_str = t_s
                        source = "yfinance"
        except Exception:
            pass

    tdnet_earnings = [
        d
        for d in disclosures
        if ("決算短信" in d.get("title", "") or "四半期決算" in d.get("title", ""))
    ]
    if tdnet_earnings:
        top = tdnet_earnings[0]
        if not time_str and top.get("time"):
            time_str = f"{top['time']}（TDnet開示）"
        if not date_str and top.get("date"):
            date_str = top["date"]
        if not source:
            source = "tdnet"

    if date_str and time_str:
        label = f"{date_str} {time_str}"
    elif date_str:
        label = f"{date_str}（時刻未定）"
    elif time_str:
        label = time_str
    else:
        label = "未定"

    alert = get_earnings_alert(date_str)
    return {
        "date": date_str,
        "time": time_str,
        "label": label,
        "source": source,
        "is_approaching": alert["is_approaching"],
        "days_left": alert["days_left"],
        "alert_badge": alert["badge"],
    }


def detect_highlights(
    day_pct: float,
    last_vol_x: float,
    last_rsi: float,
    is_approaching: bool,
    days_left: int | None,
) -> list[str]:
    """「本日の注目」ピックアップ条件を判定し、理由ラベル一覧を返す。"""
    reasons: list[str] = []
    if abs(day_pct) >= 5.0:
        reasons.append(f"前日比{day_pct:+.1f}%")
    if last_vol_x >= 2.0:
        reasons.append(f"出来高{last_vol_x:.1f}x")
    if last_rsi >= 70.0:
        reasons.append(f"RSI過熱({last_rsi:.0f})")
    elif last_rsi <= 30.0:
        reasons.append(f"RSI売られすぎ({last_rsi:.0f})")
    if is_approaching:
        if days_left == 0:
            reasons.append("決算本日")
        elif days_left is not None:
            reasons.append(f"決算あと{days_left}日")
        else:
            reasons.append("決算接近")
    return reasons


def _target_tdnet_dates() -> list[str]:
    """JST基準でチェック対象日（前営業日・当日）の YYYYMMDD リストを返す。"""
    jst = datetime.timezone(datetime.timedelta(hours=9))
    today = datetime.datetime.now(jst).date()

    prev_delta = 3 if today.weekday() == 0 else 1
    prev_day = today - datetime.timedelta(days=prev_delta)

    dates = []
    for d in (prev_day, today):
        s = d.strftime("%Y%m%d")
        if s not in dates:
            dates.append(s)
    return dates


def _fetch_html(url: str, timeout: int = 12) -> str | None:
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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        for enc in ("utf-8", "cp932", "euc_jp"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="ignore")
    except Exception:
        return None


def fetch_tdnet_disclosures_for_date(
    yyyymmdd: str, target_codes: set[str], max_pages: int = 5
) -> dict[str, list[dict]]:
    """指定日(YYYYMMDD)のTDnet一覧ページを巡回し、対象銘柄コードの適時開示を抽出する。"""
    found: dict[str, list[dict]] = {c: [] for c in target_codes}
    seen_keys: set[tuple[str, str, str]] = set()

    for page_idx in range(1, max_pages + 1):
        url = f"{TDNET_BASE_URL}/I_list_{page_idx:03d}_{yyyymmdd}.html"
        html = _fetch_html(url)
        if not html:
            break

        tr_list = re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S | re.I)
        if not tr_list:
            break

        for tr in tr_list:
            td_list = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S | re.I)
            if len(td_list) < 4:
                continue

            time_txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", td_list[0])).strip()
            code_txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", td_list[1])).strip()
            title_txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", td_list[3])).strip()

            code_digits = re.sub(r"[^A-Za-z0-9]", "", code_txt)
            matched_code = None
            for c in target_codes:
                if code_digits == c or code_digits == f"{c}0" or code_txt.startswith(c):
                    matched_code = c
                    break

            if not matched_code:
                continue

            href_match = re.search(r'href=["\']([^"\']+\.pdf)["\']', tr, flags=re.I)
            pdf_url = ""
            if href_match:
                href = href_match.group(1)
                if href.startswith("http"):
                    pdf_url = href
                elif href.startswith("/"):
                    pdf_url = f"https://www.release.tdnet.info{href}"
                else:
                    pdf_url = f"{TDNET_BASE_URL}/{href}"

            dedup_key = (matched_code, yyyymmdd, title_txt)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            date_label = f"{yyyymmdd[4:6]}/{yyyymmdd[6:8]}"
            found[matched_code].append(
                {
                    "date": date_label,
                    "time": time_txt,
                    "title": title_txt or "適時開示あり",
                    "url": pdf_url,
                }
            )

    return found


def fetch_all_tdnet_disclosures(codes: list[str]) -> dict[str, list[dict]]:
    """前営業日・当日のTDnet適時開示を銘柄コードごとにまとめて返す。"""
    target_codes = {c.strip() for c in codes if c.strip()}
    combined: dict[str, list[dict]] = {c: [] for c in target_codes}
    if not target_codes:
        return combined

    try:
        for yyyymmdd in _target_tdnet_dates():
            day_map = fetch_tdnet_disclosures_for_date(yyyymmdd, target_codes)
            for c, items in day_map.items():
                combined[c].extend(items)
    except Exception:
        pass

    return combined


def fetch_news(name: str, code: str, max_age_days: int = 3, limit: int = 3) -> list[dict]:
    """直近 max_age_days 日以内のGoogleニュースRSS記事のみを取得する。"""
    query = urllib.parse.quote(f'("{name}" OR {code}) when:{max_age_days}d')
    url = f"https://news.google.com/rss/search?q={query}&hl=ja&gl=JP&ceid=JP:ja"

    try:
        feed = feedparser.parse(url)
    except Exception:
        return []

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    items = []
    seen_titles: set[str] = set()

    for entry in feed.entries:
        title = entry.get("title", "タイトルなし").strip()
        if not title or title in seen_titles:
            continue

        pub_raw = entry.get("published", "")
        if pub_raw:
            try:
                pub_dt = email.utils.parsedate_to_datetime(pub_raw)
                if pub_dt.tzinfo is None:
                    pub_dt = pub_dt.replace(tzinfo=datetime.timezone.utc)
                if (now_utc - pub_dt).total_seconds() > max_age_days * 86400:
                    continue
            except Exception:
                pass

        seen_titles.add(title)
        items.append(
            {
                "title": title,
                "link": entry.get("link", ""),
                "published": pub_raw[:16],
            }
        )
        if len(items) >= limit:
            break

    return items


def _normalize_text(s: str) -> str:
    """全角英数字を半角に揃えて比較しやすくする。"""
    return s.translate(
        str.maketrans(
            "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
            "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
        )
    ).lower()


def fetch_ratings(name: str, code: str, max_age_days: int = 3, limit: int = 3) -> list[dict]:
    """直近の証券会社レーティング・目標株価ニュースを取得する（なければ空リスト）。"""
    kw = "レーティング OR レイティング OR 目標株価 OR 格上げ OR 格下げ OR 新規カバレッジ"
    query = urllib.parse.quote(f'("{name}" OR {code}) ({kw}) when:{max_age_days}d')
    url = f"https://news.google.com/rss/search?q={query}&hl=ja&gl=JP&ceid=JP:ja"

    try:
        feed = feedparser.parse(url)
    except Exception:
        return []

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    norm_name = _normalize_text(name).replace(" ", "")
    norm_code = _normalize_text(code)
    rating_words = (
        "レーティング",
        "レイティング",
        "目標株価",
        "格上げ",
        "格下げ",
        "カバレッジ",
        "投資判断",
    )

    items = []
    seen_titles: set[str] = set()

    for entry in feed.entries[:10]:
        title = entry.get("title", "").strip()
        if not title or title in seen_titles:
            continue

        pub_raw = entry.get("published", "")
        if pub_raw:
            try:
                pub_dt = email.utils.parsedate_to_datetime(pub_raw)
                if pub_dt.tzinfo is None:
                    pub_dt = pub_dt.replace(tzinfo=datetime.timezone.utc)
                if (now_utc - pub_dt).total_seconds() > max_age_days * 86400:
                    continue
            except Exception:
                pass

        norm_title = _normalize_text(title).replace(" ", "")
        has_stock = (norm_name and norm_name in norm_title) or (
            norm_code and norm_code in norm_title
        )
        has_rating_kw = any(w in title for w in rating_words)

        if not (has_stock and has_rating_kw):
            continue

        seen_titles.add(title)
        items.append(
            {
                "title": title,
                "link": entry.get("link", ""),
                "published": pub_raw[:16],
            }
        )
        if len(items) >= limit:
            break

    return items


def format_ratings_html(ratings: list[dict]) -> str:
    """レーティング発表があるときだけHTMLブロックを返し、ないときは空文字を返す。"""
    if not ratings:
        return ""

    lis = []
    for r in ratings:
        pub = f"<small>({r['published']})</small>" if r.get("published") else ""
        if r.get("link"):
            title_part = f"<a href='{r['link']}' style='color:#6b21a8;font-weight:bold;'>{r['title']}</a>"
        else:
            title_part = f"<b>{r['title']}</b>"
        lis.append(f"<li>{title_part} {pub}</li>")

    return (
        "<div style='margin:8px 0;padding:8px 10px;background:#faf5ff;border-left:3px solid #7e22ce;font-size:12px;color:#581c87;'>"
        "<b>証券会社レーティング・目標株価</b>"
        f"<ul style='margin:4px 0 0 18px;padding:0;'>{''.join(lis)}</ul>"
        "</div>"
    )


def safe_filename(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", ticker) + ".png"


def make_chart_png(ticker: str, name: str, df: pd.DataFrame) -> bytes:
    sub = df.tail(60).copy().dropna(subset=["Open", "High", "Low", "Close"])
    x = np.arange(len(sub))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.2, 4.4), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    body_width = 0.58
    for idx, (_, row) in enumerate(sub.iterrows()):
        o = float(row["Open"])
        h = float(row["High"])
        l = float(row["Low"])
        c = float(row["Close"])

        is_up = c >= o
        color = "#dc2626" if is_up else "#2563eb"

        ax1.vlines(idx, l, h, color=color, linewidth=1.0, zorder=2)

        body_bottom = min(o, c)
        body_height = abs(c - o)
        if body_height == 0:
            ax1.hlines(
                c,
                idx - body_width / 2,
                idx + body_width / 2,
                color=color,
                linewidth=1.4,
                zorder=3,
            )
        else:
            rect = Rectangle(
                (idx - body_width / 2, body_bottom),
                body_width,
                body_height,
                facecolor=color,
                edgecolor=color,
                linewidth=0.8,
                alpha=0.9,
                zorder=3,
            )
            ax1.add_patch(rect)

    ax1.plot(x, sub["MA25"].to_numpy(), label="MA25", linewidth=1.2, linestyle="--", color="#0ea5e9", zorder=4)
    ax1.plot(x, sub["MA75"].to_numpy(), label="MA75", linewidth=1.2, linestyle=":", color="#d97706", zorder=4)

    ax1.plot([], [], color="#dc2626", linewidth=4, label="Bull (Close>=Open)")
    ax1.plot([], [], color="#2563eb", linewidth=4, label="Bear (Close<Open)")

    ax1.set_title(f"{name} ({ticker}) - 60D Candlestick & RSI", fontsize=10)
    ax1.legend(loc="upper left", fontsize=7.5, ncol=2)
    ax1.grid(True, alpha=0.3)

    ax2.plot(x, sub["RSI"].to_numpy(), label="RSI(14)", linewidth=1.3, color="#7c3aed")
    ax2.axhline(70, color="#dc2626", linestyle="--", linewidth=0.8, alpha=0.7)
    ax2.axhline(30, color="#059669", linestyle="--", linewidth=0.8, alpha=0.7)
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)

    tick_step = max(1, len(sub) // 6)
    tick_positions = list(range(0, len(sub), tick_step))
    if (len(sub) - 1) not in tick_positions:
        tick_positions.append(len(sub) - 1)

    date_labels = [
        pd.Timestamp(sub.index[pos]).strftime("%m/%d") for pos in tick_positions
    ]
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels(date_labels, rotation=25, ha="right", fontsize=8)

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def format_tdnet_html(disclosures: list[dict]) -> str:
    if not disclosures:
        return (
            "<div style='margin:8px 0;padding:8px 10px;background:#f9fafb;border-left:3px solid #9ca3af;font-size:12px;color:#4b5563;'>"
            "<b>TDnet 適時開示（前営業日〜当日）</b>：該当なし"
            "</div>"
        )

    lis = []
    for d in disclosures:
        meta = f"[{d['date']} {d['time']}]".strip()
        if d.get("url"):
            title_part = f"<a href='{d['url']}' style='color:#1d4ed8;font-weight:bold;'>{d['title']}</a>"
        else:
            title_part = f"<b>{d['title']}</b>"
        lis.append(f"<li><small>{meta}</small> {title_part}</li>")

    return (
        "<div style='margin:8px 0;padding:8px 10px;background:#eff6ff;border-left:3px solid #2563eb;font-size:12px;color:#1e3a8a;'>"
        "<b>TDnet 適時開示（前営業日〜当日）</b>"
        f"<ul style='margin:4px 0 0 18px;padding:0;'>{''.join(lis)}</ul>"
        "</div>"
    )


def _shorten(text: str, max_len: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def build_highlights_html(entries: list[dict]) -> str:
    """メール冒頭に表示する「本日の注目」ブロック（全銘柄カードは別途残す）。"""
    highlights = [e for e in entries if e["highlight_reasons"]]
    if not highlights:
        return (
            "<div style='margin:0 0 16px 0;padding:10px 14px;background:#f8fafc;"
            "border:1px solid #cbd5e1;border-radius:8px;font-family:sans-serif;color:#475569;font-size:13px;'>"
            "<b>⭐ 本日の注目：</b>急変（±5%超）・出来高2倍超・RSI極値・決算7日以内の該当銘柄なし（全銘柄は下に表示）"
            "</div>"
        )

    rows = []
    for e in highlights:
        reasons = " / ".join(e["highlight_reasons"])
        rsi_html = format_rsi_html(e["last_rsi"], compact=True)
        rows.append(
            f"<li style='margin:4px 0;'><b>{e['name']} ({e['code']})</b> — "
            f"<span style='color:#b91c1c;font-weight:bold;'>{reasons}</span> "
            f"<small>(終値 {e['close']:,.1f}, {rsi_html}, 出来高 {e['last_vol_x']:.1f}x)</small></li>"
        )

    return (
        "<div style='margin:0 0 16px 0;padding:12px 14px;background:#fffbeb;"
        "border:1px solid #f59e0b;border-radius:8px;font-family:sans-serif;color:#78350f;font-size:13px;'>"
        f"<div style='font-weight:bold;margin-bottom:6px;'>⭐ 本日の注目（{len(highlights)}銘柄／全{len(entries)}銘柄は下に表示）</div>"
        f"<ul style='margin:0 0 0 18px;padding:0;'>{''.join(rows)}</ul>"
        "</div>"
    )


def build_line_summary(entries: list[dict], max_chars: int = LINE_MAX_CHARS) -> str:
    """冒頭に「本日の注目」を置き、全銘柄サマリーもできる限り収めるLINE要約。"""
    highlights = [e for e in entries if e["highlight_reasons"]]
    header_lines = [f"📊 日次サマリー ({len(entries)}銘柄)"]
    if highlights:
        hl_txt = " / ".join(
            f"{e['name']}({','.join(e['highlight_reasons'])})" for e in highlights
        )
        header_lines.append("⭐ 本日の注目: " + _shorten(hl_txt, 260))
    else:
        header_lines.append("⭐ 本日の注目: 該当なし")

    for mode in (1, 2, 3):
        blocks = list(header_lines)
        for e in entries:
            alert_tag = f" {e['alert_badge']}" if e["is_approaching"] else ""
            line1 = (
                f"{e['name']}({e['code']}) [{e['sig_short']}]{alert_tag} "
                f"{e['close']:,.1f} ({e['day_pct']:+.1f}%)"
            )
            line2 = (
                f"  1W:{e['w1_pct']} 1M:{e['m1_pct']} RSI:{e['last_rsi']:.0f} "
                f"乖離:{e['last_div25']:+.1f}% 出来高:{e['last_vol_x']:.1f}x"
            )
            extras = []
            if mode in (1, 2):
                if e["is_approaching"] and e["earnings_label"]:
                    extras.append(f"  決算:{e['earnings_label']}")
                if e["tdnet_top"]:
                    lim = 32 if mode == 1 else 20
                    extras.append(f"  開示:{_shorten(e['tdnet_top'], lim)}")
                if e["rating_top"]:
                    lim = 28 if mode == 1 else 18
                    extras.append(f"  評価:{_shorten(e['rating_top'], lim)}")
                blocks.append("\n".join([line1, line2] + extras))
            else:
                compact = (
                    f"{e['name']}{alert_tag} {e['close']:,.0f}({e['day_pct']:+.1f}%) "
                    f"RSI{e['last_rsi']:.0f} 乖離{e['last_div25']:+.1f}%"
                )
                if e["tdnet_top"]:
                    compact += f" [開:{_shorten(e['tdnet_top'], 14)}]"
                blocks.append(compact)

        text = "\n".join(blocks).strip()
        if len(text) <= max_chars:
            return text

    return text[: max_chars - 20] + "\n…(文字数上限到達)"


def build_report() -> tuple[str, str]:
    """(html_body, line_summary_text) を返す。"""
    os.makedirs(CHARTS_DIR, exist_ok=True)

    with open("watchlist.json", "r", encoding="utf-8") as f:
        watchlist = json.load(f)

    schedule_map = load_earnings_schedule()
    codes = [item.get("code", item["ticker"].replace(".T", "")) for item in watchlist]
    tdnet_map = fetch_all_tdnet_disclosures(codes)

    sections_html = []
    line_entries = []

    sig_short_map = {
        "利確・警戒": "警戒",
        "押し目買い検討": "押し目",
        "ホールド（上昇基調）": "上昇",
        "様子見（調整・トレンド確認）": "様子見",
    }

    for item in watchlist:
        ticker = item["ticker"]
        code = item.get("code", ticker.replace(".T", ""))
        name = item.get("name", ticker)

        df = yf.download(ticker, period="6mo", interval="1d", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        if df.empty or len(df) < 30:
            sections_html.append(f"<p><b>{name} ({ticker})</b>: データ取得に失敗しました。</p>")
            line_entries.append(
                {
                    "name": name,
                    "code": code,
                    "sig_short": "取得失敗",
                    "close": 0.0,
                    "day_pct": 0.0,
                    "w1_pct": "—",
                    "m1_pct": "—",
                    "last_rsi": 0.0,
                    "last_div25": 0.0,
                    "last_vol_x": 0.0,
                    "is_approaching": False,
                    "days_left": None,
                    "alert_badge": "",
                    "earnings_label": "",
                    "tdnet_top": "",
                    "rating_top": "",
                    "highlight_reasons": [],
                }
            )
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

        sig_label, sig_color = judge_signal(last_close, last_ma25, last_ma75, last_rsi)

        filename = safe_filename(ticker)
        filepath = os.path.join(CHARTS_DIR, filename)
        png_bytes = make_chart_png(ticker, name, df)
        with open(filepath, "wb") as img_f:
            img_f.write(png_bytes)

        chart_url = (
            f"https://raw.githubusercontent.com/{REPO_OWNER}/{REPO_NAME}/{BRANCH}/{CHARTS_DIR}/{filename}"
        )

        disclosures = tdnet_map.get(code, [])
        tdnet_html = format_tdnet_html(disclosures)

        earnings_info = fetch_earnings_info(ticker, code, schedule_map, disclosures)
        highlight_reasons = detect_highlights(
            day_pct=day_pct,
            last_vol_x=last_vol_x,
            last_rsi=last_rsi,
            is_approaching=earnings_info["is_approaching"],
            days_left=earnings_info["days_left"],
        )

        ratings = fetch_ratings(name, code, max_age_days=3, limit=3)
        ratings_html = format_ratings_html(ratings)

        news_items = fetch_news(name, code, max_age_days=3, limit=3)
        news_html = (
            "".join(
                f"<li><a href='{n['link']}'>{n['title']}</a> <small>({n['published']})</small></li>"
                for n in news_items
            )
            or "<li>直近3日以内のニュースなし</li>"
        )

        card_border = "#dc2626" if earnings_info["is_approaching"] else "#d1d5db"
        card_bg = "#fff7ed" if earnings_info["is_approaching"] else "#ffffff"
        alert_badge_html = (
            f"<span style='background:#dc2626;color:#fff;padding:3px 10px;border-radius:12px;"
            f"font-size:12px;font-weight:bold;margin-left:6px;'>{earnings_info['alert_badge']}</span>"
            if earnings_info["is_approaching"]
            else ""
        )
        highlight_badge_html = (
            f"<span style='background:#d97706;color:#fff;padding:3px 9px;border-radius:12px;"
            f"font-size:11px;font-weight:bold;margin-left:6px;'>⭐注目</span>"
            if highlight_reasons
            else ""
        )
        earnings_line_style = (
            "margin:4px 0;padding:6px 8px;background:#fef2f2;border-left:3px solid #dc2626;"
            "font-size:12px;color:#991b1b;font-weight:bold;"
            if earnings_info["is_approaching"]
            else "margin:4px 0;font-size:12px;color:#0f172a;"
        )

        card_html = f"""
        <div style="border:2px solid {card_border};background:{card_bg};border-radius:8px;padding:14px;margin-bottom:18px;font-family:sans-serif;">
          <div style="margin-bottom:8px;">
            <span style="font-size:16px;font-weight:bold;">■ {name} ({ticker})</span>
            <span style="background:{sig_color};color:#fff;padding:3px 10px;border-radius:12px;font-size:12px;font-weight:bold;margin-left:8px;">
              {sig_label}
            </span>
            {highlight_badge_html}
            {alert_badge_html}
          </div>
          <p style="margin:4px 0;font-size:14px;">
            <b>終値: {last_close:,.2f}</b>（前日比: <b>{day_pct:+.2f}%</b> / 1週比: <b>{w1_pct}</b> / 1か月比: <b>{m1_pct}</b>）
          </p>
          <p style="margin:4px 0;font-size:13px;color:#374151;">
            RSI(14): {format_rsi_html(last_rsi, rsi_diff)}｜
            25日線乖離: <b>{last_div25:+.2f}%</b> {arrow(div_diff)}（25日線 {last_ma25:,.1f} / 75日線 {last_ma75:,.1f}）｜
            出来高倍率: <b>{last_vol_x:.2f}x</b>
          </p>
          <p style="{earnings_line_style}">
            📅 <b>決算発表予定:</b> {earnings_info['label']}
            {(' — ' + earnings_info['alert_badge']) if earnings_info['is_approaching'] else ''}
          </p>
          {tdnet_html}
          {ratings_html}
          <div style="margin:12px 0;">
            <img src="{chart_url}" alt="{name} chart" width="640" style="display:block;max-width:100%;height:auto;border-radius:4px;" />
          </div>
          <div style="font-size:12px;color:#374151;">
            <b>最新ニュース・IR関連（GoogleニュースRSS・直近3日以内）</b>
            <ul style="margin:4px 0 0 18px;padding:0;">{news_html}</ul>
          </div>
        </div>
        """
        sections_html.append(card_html)

        line_entries.append(
            {
                "name": name,
                "code": code,
                "sig_short": sig_short_map.get(sig_label, sig_label),
                "close": last_close,
                "day_pct": day_pct,
                "w1_pct": w1_pct,
                "m1_pct": m1_pct,
                "last_rsi": last_rsi,
                "last_div25": last_div25,
                "last_vol_x": last_vol_x,
                "is_approaching": earnings_info["is_approaching"],
                "days_left": earnings_info["days_left"],
                "alert_badge": earnings_info["alert_badge"],
                "earnings_label": earnings_info["label"],
                "tdnet_top": disclosures[0]["title"] if disclosures else "",
                "rating_top": ratings[0]["title"] if ratings else "",
                "highlight_reasons": highlight_reasons,
            }
        )

    highlights_html = build_highlights_html(line_entries)

    html_body = f"""<!DOCTYPE html>
<html>
  <body style="margin:0;padding:12px;background:#ffffff;color:#111827;">
    <h2 style="font-family:sans-serif;margin-top:0;">日次 株価・チャート・適時開示・ニュースレポート</h2>
    {highlights_html}
    {"".join(sections_html)}
  </body>
</html>
"""

    line_text = build_line_summary(line_entries)
    return html_body, line_text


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


def send_line(text: str) -> None:
    token = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
    user_id = os.environ.get("LINE_USER_ID", "").strip()
    if not token or not user_id:
        print("[LINE] LINE_CHANNEL_ACCESS_TOKEN または LINE_USER_ID が未設定のためスキップします。")
        return

    payload = json.dumps(
        {
            "to": user_id,
            "messages": [{"type": "text", "text": text}],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        LINE_PUSH_URL,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            print(f"[LINE] 送信完了 (status={resp.status})")
    except Exception as e:
        print(f"[LINE] 送信エラー（スキップ）: {e}")


def is_jst_skip_day() -> bool:
    """JST基準で日曜(6)または月曜(0)なら True。土曜(5)は False（送信する）。"""
    jst = datetime.timezone(datetime.timedelta(hours=9))
    weekday = datetime.datetime.now(jst).weekday()
    return weekday in (0, 6)


def main() -> None:
    force_send = os.environ.get("FORCE_SEND", "").strip() == "1"

    if is_jst_skip_day() and not force_send:
        print("[SKIP] JST日曜・月曜のため送信しません。")
        return

    if force_send:
        print("[FORCE] 手動テストのため曜日スキップを解除して送信します。")

    html_body, line_text = build_report()
    send_email("日次 株価・チャート・適時開示・ニュースレポート", html_body)
    send_line(line_text)


if __name__ == "__main__":
    main()
