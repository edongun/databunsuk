"""
[본 수집] 퍼시 잭슨 메인 시리즈 17권 Goodreads 리뷰 자동 수집 - 오래된 리뷰순, 책당 출간 후 영어 3,500건
(출간 전 기대 리뷰도 pre_release=1로 표시해 저장하되, 목표 건수에는 세지 않음)
(출간일 30일 전보다 앞선 리뷰는 본문을 펼치지 않고 빠르게 지나감 → text_expanded=0으로 표시)

- m01_pilot_crawl.py에서 검증한 함수(정렬 적용, 카드 읽기, 더보기)를 그대로 가져다 쓴다.
  그래서 m01_pilot_crawl.py가 같은 폴더에 있어야 한다.
- 책 주소는 BOOKS 목록에 직접 넣은 값만 쓴다. (검색으로 찾지 않음)
- 사람이 없어도 끝까지 돈다: 입력을 기다리지 않고, 한 권이 실패하면 기록만 하고 다음 책으로 넘어간다.
- 중간에 꺼져도 다시 실행하면 끝난 책은 건너뛰고 이어서 돈다. (끝나지 않은 책은 처음부터 다시)
- 실행 중에는 윈도우 절전 모드로 들어가지 않게 막는다. (노트북 덮개를 닫으면 잠들 수 있음)

수집하는 정보: 책 정보, 리뷰 날짜, 출간 전 여부, 별점, 책장 태그(글자만), 언어 판별 결과, 리뷰 본문, 수집 일시
수집하지 않는 정보: 리뷰어 이름, 프로필, 사용자 ID, 리뷰 URL 등 개인 정보 일체
로그인, CAPTCHA, 접근 제한은 우회하지 않는다. 막히면 그 책을 실패로 기록하고 넘어간다.

실행: python m02_crawl_all.py
결과: data/raw/책별 CSV, data/raw/all_books.csv, data/raw/crawl_summary.txt, logs/run_log.txt
"""

import csv
import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from selenium import webdriver
from selenium.common.exceptions import StaleElementReferenceException, WebDriverException

import m01_pilot_crawl as m01  # 검증된 함수 재사용

# m01의 열에 출간 전 여부(pre_release)를 리뷰 날짜 바로 뒤에 추가
FIELDS = list(m01.FIELDS)
FIELDS.insert(FIELDS.index("review_date_raw") + 1, "pre_release")
FIELDS.insert(FIELDS.index("review_text") + 1, "text_expanded")  # 1: 본문 전체를 펼쳐서 저장, 0: 빠른 처리(긴 글은 잘렸을 수 있음)

# ── 1. 설정 ─────────────────────────────────────────────
TARGET_ENGLISH = 3500      # 책 1권당 목표: 영어 리뷰 건수
PAUSE_BETWEEN_BOOKS = 20   # 책 사이 대기 (초)
MAX_ATTEMPTS = 3           # 한 권을 최대 몇 번까지 다시 시도할지
MAX_ROWS_PER_BOOK = 20000  # 출간 전 리뷰가 너무 많을 때를 대비한 책당 최대 저장 건수 (안전장치)
FAST_MARGIN_DAYS = 30      # 출간일 30일 전보다 앞선 리뷰만 '빠른 처리'(본문 펼치지 않음). 출간일이 조금 틀려도 출간 후 리뷰는 안전
FAST_PAUSE = 0.5           # 한 페이지 30건이 모두 빠른 처리 대상일 때 다음 페이지 전 대기 (초)
NORMAL_PAUSE = m01.PAUSE_AFTER_LOAD

PJO = "Percy Jackson and the Olympians"
HOO = "The Heroes of Olympus"
TOA = "The Trials of Apollo"

# 출간 연도와 출간일(pub_date, 미국 초판 기준)은 기억에 의존한 값이므로 Goodreads 책 페이지에서 한 번 확인할 것
# pub_date 이전에 작성된 리뷰는 '출간 전 기대 리뷰'로 표시(pre_release=1)하고 목표 건수에는 세지 않는다
BOOKS = [
    {"title": "The Lightning Thief",          "series": PJO, "book_no": 1, "year": 2005, "pub_date": "2005-06-28",
     "url": "https://www.goodreads.com/book/show/2167829.The_Lightning_Thief"},
    {"title": "The Sea of Monsters",          "series": PJO, "book_no": 2, "year": 2006, "pub_date": "2006-04-01",
     "url": "https://www.goodreads.com/book/show/40727118-the-sea-of-monsters"},
    {"title": "The Titan's Curse",            "series": PJO, "book_no": 3, "year": 2007, "pub_date": "2007-05-01",
     "url": "https://www.goodreads.com/book/show/561456.The_Titan_s_Curse"},
    {"title": "The Battle of the Labyrinth",  "series": PJO, "book_no": 4, "year": 2008, "pub_date": "2008-05-06",
     "url": "https://www.goodreads.com/book/show/8130423-the-battle-of-the-labyrinth"},
    {"title": "The Last Olympian",            "series": PJO, "book_no": 5, "year": 2009, "pub_date": "2009-05-05",
     "url": "https://www.goodreads.com/book/show/4556058-the-last-olympian"},
    {"title": "The Lost Hero",                "series": HOO, "book_no": 1, "year": 2010, "pub_date": "2010-10-12",
     "url": "https://www.goodreads.com/book/show/7736182-the-lost-hero"},
    {"title": "The Son of Neptune",           "series": HOO, "book_no": 2, "year": 2011, "pub_date": "2011-10-04",
     "url": "https://www.goodreads.com/book/show/12517455-the-son-of-neptune"},
    {"title": "The Mark of Athena",           "series": HOO, "book_no": 3, "year": 2012, "pub_date": "2012-10-02",
     "url": "https://www.goodreads.com/book/show/53939777-the-mark-of-athena"},
    {"title": "The House of Hades",           "series": HOO, "book_no": 4, "year": 2013, "pub_date": "2013-10-08",
     "url": "https://www.goodreads.com/book/show/20246699-the-house-of-hades"},
    {"title": "The Blood of Olympus",         "series": HOO, "book_no": 5, "year": 2014, "pub_date": "2014-10-07",
     "url": "https://www.goodreads.com/book/show/18889300-the-blood-of-olympus"},
    {"title": "The Hidden Oracle",            "series": TOA, "book_no": 1, "year": 2016, "pub_date": "2016-05-03",
     "url": "https://www.goodreads.com/book/show/26252859-the-hidden-oracle"},
    {"title": "The Dark Prophecy",            "series": TOA, "book_no": 2, "year": 2017, "pub_date": "2017-05-02",
     "url": "https://www.goodreads.com/book/show/30145666-the-dark-prophecy"},
    {"title": "The Burning Maze",             "series": TOA, "book_no": 3, "year": 2018, "pub_date": "2018-05-01",
     "url": "https://www.goodreads.com/book/show/28006096-the-burning-maze"},
    {"title": "The Tyrant's Tomb",            "series": TOA, "book_no": 4, "year": 2019, "pub_date": "2019-09-24",
     "url": "https://www.goodreads.com/book/show/28006109-the-tyrant-s-tomb"},
    {"title": "The Tower of Nero",            "series": TOA, "book_no": 5, "year": 2020, "pub_date": "2020-10-06",
     "url": "https://www.goodreads.com/book/show/48717744-the-tower-of-nero"},
    {"title": "The Chalice of the Gods",      "series": PJO, "book_no": 6, "year": 2023, "pub_date": "2023-09-26",
     "url": "https://www.goodreads.com/book/show/63035432-the-chalice-of-the-gods"},
    {"title": "Wrath of the Triple Goddess",  "series": PJO, "book_no": 7, "year": 2024, "pub_date": "2024-09-24",
     "url": "https://www.goodreads.com/book/show/199190261-wrath-of-the-triple-goddess"},
]

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
LOG_DIR = BASE_DIR / "logs"
SHOT_DIR = LOG_DIR / "screenshots"
PROGRESS_JSON = RAW_DIR / "progress.json"
ALL_CSV = RAW_DIR / "all_books.csv"
SUMMARY_TXT = RAW_DIR / "crawl_summary.txt"
RUN_LOG = LOG_DIR / "run_log.txt"

# ── 2. 기록 ─────────────────────────────────────────────
def log(message):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    with RUN_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_json(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def slug_for(book):
    return re.sub(r"[^a-z0-9]+", "_", book["title"].casefold()).strip("_")


def file_for(index, book):
    return RAW_DIR / f"{index:02d}_{slug_for(book)}.csv"


def keep_awake(on):
    """윈도우가 실행 중에 절전 모드로 들어가지 않게 한다. (화면은 꺼져도 됨)"""
    if sys.platform != "win32":
        return
    import ctypes
    es_continuous, es_system_required = 0x80000000, 0x00000001
    flags = es_continuous | (es_system_required if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def new_driver():
    options = webdriver.ChromeOptions()
    options.add_argument("--start-maximized")
    options.add_argument("--lang=en-US")
    # 창이 가려지거나 최소화돼도 페이지가 느려지지 않게
    options.add_argument("--disable-background-timer-throttling")
    options.add_argument("--disable-backgrounding-occluded-windows")
    options.add_argument("--disable-renderer-backgrounding")
    return webdriver.Chrome(options=options)


def close_driver(driver):
    try:
        driver.quit()
    except Exception:
        pass


# ── 3. 한 권 수집 ───────────────────────────────────────
def apply_oldest_sort(driver, reviews_url):
    """Filters 창에서 Oldest first + English를 고르고, 맨 위 날짜로 검증한다. 입력을 기다리지 않는다."""
    driver.get(reviews_url)
    if not m01.wait_for_cards(driver, 20):
        time.sleep(15)
        driver.get(reviews_url)
        if not m01.wait_for_cards(driver, 20):
            return None, "리뷰가 보이지 않음 (차단 또는 로그인 요구 가능성)"
    baseline = m01.first_dates(driver)
    if not baseline:
        return None, "리뷰 날짜를 읽지 못함"
    if m01.looks_oldest(baseline, []):
        return "기본 정렬이 이미 오래된순", ""
    picked, english = m01.try_ui_sort(driver)
    if picked:
        m01.wait_for_cards(driver)
        if m01.looks_oldest(m01.first_dates(driver), baseline):
            return f"Filters 창: Oldest first + {'English' if english else '전체 언어'}", ""
    return None, "오래된순 정렬을 적용하거나 검증하지 못함"


def crawl_book(driver, book, reviews_url, out_csv):
    sort_method, problem = apply_oldest_sort(driver, reviews_url)
    if sort_method is None:
        return {"status": "failed", "stop_reason": problem}
    log(f"  페이지 제목: {driver.title}")
    log(f"  정렬: {sort_method}")

    seen = set()
    count = english = pre_release = fast_saved = failed_loads = pages = 0
    fast_cutoff = (datetime.strptime(book["pub_date"], "%Y-%m-%d")
                   - timedelta(days=FAST_MARGIN_DAYS)).strftime("%Y-%m-%d")
    first_date = last_date = ""
    stop_reason = "알 수 없음"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        while english < TARGET_ENGLISH:
            pages += 1
            page_all_fast = True
            for card in m01.get_cards(driver):
                # 날짜를 먼저 읽고(본문을 펼치지 않아도 보임), 리뷰마다 빠른 처리 여부를 정한다
                try:
                    info = driver.execute_script(m01.CARD_JS, card)
                except (StaleElementReferenceException, WebDriverException):
                    continue
                peek_date = m01.parse_date(m01.find_date(info))
                fast = bool(peek_date) and peek_date < fast_cutoff  # 날짜를 못 읽으면 꼼꼼하게 처리
                if not fast:
                    page_all_fast = False
                    m01.expand_card(driver, card)
                    try:
                        info = driver.execute_script(m01.CARD_JS, card)
                    except (StaleElementReferenceException, WebDriverException):
                        continue
                text = m01.clean(info.get("text"))
                text = m01.clean(re.sub(r"\s*(show more|show less|read more)\s*$", "", text, flags=re.I))
                if not text:
                    continue
                raw_date = m01.find_date(info)
                key = (m01.key_for(text), raw_date)
                if key in seen:
                    continue
                seen.add(key)
                lang = m01.detect_lang(text)
                review_date = m01.parse_date(raw_date)
                is_pre = bool(review_date) and review_date < book["pub_date"]
                count += 1
                pre_release += is_pre
                fast_saved += fast
                english += (lang == "en") and not is_pre  # 목표는 출간 후 영어 리뷰로만 센다
                last_date = review_date or last_date
                first_date = first_date or last_date
                writer.writerow({
                    "collect_order": count,
                    "book_title": book["title"],
                    "series": book["series"],
                    "book_no": book["book_no"],
                    "first_published_year": book["year"],
                    "review_date": review_date,
                    "review_date_raw": raw_date,
                    "pre_release": int(is_pre),
                    "star_rating": m01.parse_rating(info.get("ratings")),
                    "shelves": ";".join(info.get("shelves") or []),
                    "lang": lang,
                    "review_text": text,
                    "text_expanded": int(not fast),
                    "crawled_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
                if english >= TARGET_ENGLISH or count >= MAX_ROWS_PER_BOOK:
                    break
            f.flush()
            print(f"    출간 후 영어 {english:,}/{TARGET_ENGLISH:,} | 출간 전 {pre_release:,} | 전체 {count:,} "
                  f"| 마지막 날짜 {last_date or '?'}{' | 빠른 처리' if page_all_fast else ''}", flush=True)
            if pages % 10 == 0:
                log(f"  진행: 출간 후 영어 {english:,}/{TARGET_ENGLISH:,}, 출간 전 {pre_release:,}, "
                    f"마지막 날짜 {last_date or '?'}")
            if english >= TARGET_ENGLISH:
                stop_reason = f"목표(출간 후 영어 리뷰 {TARGET_ENGLISH:,}건) 도달"
                break
            if count >= MAX_ROWS_PER_BOOK:
                stop_reason = f"안전 상한 {MAX_ROWS_PER_BOOK:,}건 도달 (출간 전 리뷰가 매우 많음)"
                break
            m01.PAUSE_AFTER_LOAD = FAST_PAUSE if page_all_fast else NORMAL_PAUSE
            if m01.click_load_more(driver):
                failed_loads = 0
                continue
            failed_loads += 1
            if failed_loads >= m01.MAX_FAILED_LOADS:
                stop_reason = "더 불러올 리뷰가 없음 (끝까지 수집했거나 페이지가 막힘)"
                break
            time.sleep(5)

    return {
        "status": "done", "rows": count, "english": english, "pre_release": pre_release,
        "fast_saved": fast_saved,
        "first_date": first_date,
        "last_date": last_date, "sort_method": sort_method, "stop_reason": stop_reason,
    }


# ── 4. 마무리: 전체 합치기와 요약 ────────────────────────
def merge_and_summarize(progress):
    lines = [f"=== 본 수집 요약 ({datetime.now():%Y-%m-%d %H:%M}) ===", ""]
    total_rows = total_en = 0
    with ALL_CSV.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        for index, book in enumerate(BOOKS, start=1):
            state = progress.get(slug_for(book), {})
            path = file_for(index, book)
            if state.get("status") == "done" and path.exists():
                with path.open("r", encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        writer.writerow(row)
                total_rows += state.get("rows", 0)
                total_en += state.get("english", 0)
                lines.append(f"{index:02d}. {book['title']:<30} 출간 후 영어 {state['english']:>5,} | "
                             f"출간 전 {state.get('pre_release', 0):>5,} | 전체 {state['rows']:>5,} | "
                             f"{state['first_date']} ~ {state['last_date']} | {state['stop_reason']}")
            else:
                lines.append(f"{index:02d}. {book['title']:<30} 미완료: {state.get('stop_reason', '시작 안 함')}")
    lines += ["", f"합계: 출간 후 영어 {total_en:,} / 전체 {total_rows:,}", f"전체 파일: {ALL_CSV}"]
    text = "\n".join(lines)
    SUMMARY_TXT.write_text(text, encoding="utf-8")
    print("\n" + text, flush=True)


# ── 5. 실행 ─────────────────────────────────────────────
def main():
    for folder in (RAW_DIR, LOG_DIR, SHOT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    m01.OUT_DIR = SHOT_DIR  # 더보기 실패 캡처를 logs/screenshots에 저장
    progress = load_json(PROGRESS_JSON)

    keep_awake(True)
    log(f"=== 본 수집 시작: {len(BOOKS)}권, 책당 영어 {TARGET_ENGLISH:,}건 ===")
    driver = new_driver()
    try:
        for index, book in enumerate(BOOKS, start=1):
            slug = slug_for(book)
            if progress.get(slug, {}).get("status") == "done":
                log(f"[{index:02d}/{len(BOOKS)}] {book['title']}: 이미 완료, 건너뜀")
                continue
            log(f"[{index:02d}/{len(BOOKS)}] {book['title']} 시작")

            result = {"status": "failed", "stop_reason": "시도 전"}
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    result = crawl_book(driver, book, book["url"] + "/reviews", file_for(index, book))
                except WebDriverException as exc:
                    result = {"status": "failed", "stop_reason": f"브라우저 오류: {getattr(exc, 'msg', exc)}"}
                if result["status"] == "done":
                    break
                log(f"  시도 {attempt}/{MAX_ATTEMPTS} 실패: {result['stop_reason']} → 브라우저를 새로 열고 재시도")
                close_driver(driver)
                time.sleep(30 * attempt)
                driver = new_driver()

            result["url"] = book["url"]
            result["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            progress[slug] = result
            save_json(PROGRESS_JSON, progress)
            if result["status"] == "done":
                log(f"  완료: 출간 후 영어 {result['english']:,}건, 출간 전 {result['pre_release']:,}건, "
                    f"{result['first_date']} ~ {result['last_date']} "
                    f"({result['stop_reason']})")
            else:
                log(f"  최종 실패: {result['stop_reason']}")
            time.sleep(PAUSE_BETWEEN_BOOKS)
    except KeyboardInterrupt:
        log("사용자가 중단 (Ctrl+C). 다시 실행하면 끝난 책은 건너뛰고 이어서 수집합니다.")
    finally:
        close_driver(driver)
        keep_awake(False)
        merge_and_summarize(progress)
        log("=== 본 수집 종료 ===")


if __name__ == "__main__":
    main()
