def fetch_margin_table_kabutan(code: str) -> list[dict]:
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
            status = getattr(resp, "status", "unknown")
            html = resp.read().decode("utf-8", errors="ignore")
    except Exception as e:
        print(f"[MARGIN DEBUG] {code}: fetch error -> {e}")
        return []

    has_margin_word = ("信用取引" in html) or ("信用倍率" in html)
    date_hits = re.findall(r"\b\d{1,2}/\d{1,2}\b", html)
    print(
        f"[MARGIN DEBUG] {code}: status={status}, len={len(html)}, "
        f"has_margin_word={has_margin_word}, sample_dates={date_hits[:8]}"
    )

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

    print(f"[MARGIN DEBUG] {code}: parsed_rows={len(rows)}")
    dedup: dict[str, dict] = {}
    for r in rows:
        dedup[r["ref_date"]] = r

    return [dedup[k] for k in sorted(dedup.keys())]
