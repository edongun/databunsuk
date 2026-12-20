"""
[파일럿] Goodreads 리뷰 수집 - The Lightning Thief 1권, 오래된 리뷰순

본 수집 전에 아래 네 가지를 확인하기 위한 시험 수집이다.
  1. 리뷰 카드에서 날짜를 읽을 수 있는가
  2. '오래된순' 정렬을 자동으로 적용할 수 있는가
     (Filters 창에서 Sort order = Oldest first, Language = English 선택 → 안 되면 URL 방식, 날짜로 검증)
  3. 영어 리뷰 3,500건까지 불러올 수 있는가
  4. 리뷰 작성 연도 분포는 어떤가 (2007~2009년 리뷰가 실제로 있는가)

수집하는 정보: 책 정보, 리뷰 날짜, 별점, 책장 태그(글자만), 언어 판별 결과, 리뷰 본문, 수집 일시
수집하지 않는 정보: 리뷰어 이름, 프로필, 사용자 ID, 리뷰 URL 등 개인 정보 일체
로그인, CAPTCHA, 접근 제한은 우회하지 않는다. 일반 브라우저 화면 이동만 사용한다.

설치: pip install selenium langdetect
실행: python m01_pilot_crawl.py
결과: data/pilot/pilot_lightning_thief_oldest.csv, data/pilot/pilot_summary.txt
"""

import csv
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

from langdetect import DetectorFactory, LangDetectException, detect
from selenium import webdriver
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    StaleElementReferenceException,
    WebDriverException,
)
from selenium.webdriver.common.by import By

DetectorFactory.seed = 0  # 언어 판별 결과를 실행마다 같게 고정

# ── 1. 설정 ─────────────────────────────────────────────
BOOK = {
    "title": "The Lightning Thief",
    "series": "Percy Jackson and the Olympians",
    "book_no": 1,
    "year": 2005,
    "reviews_url": "https://www.goodreads.com/book/show/2167829.The_Lightning_Thief/reviews",
}
TARGET_ENGLISH = 3500     # 책 1권당 목표: 영어 리뷰 건수 (영어가 아닌 리뷰도 저장은 하되 목표에는 세지 않음)
PAUSE_AFTER_LOAD = 2.0    # 더보기 클릭 후 대기 (서버 부담을 줄이기 위해)
WAIT_SECONDS = 20         # 새 리뷰가 뜰 때까지 기다리는 최대 시간
MAX_FAILED_LOADS = 3      # 더보기가 연속으로 실패하면 끝으로 판단
MIN_CHARS_FOR_LANG = 20   # 이보다 짧으면 언어 판별을 하지 않음

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "data" / "pilot"
OUT_CSV = OUT_DIR / "pilot_lightning_thief_oldest.csv"
SUMMARY_TXT = OUT_DIR / "pilot_summary.txt"

FIELDS = [
    "collect_order", "book_title", "series", "book_no", "first_published_year",
    "review_date", "review_date_raw", "star_rating", "shelves", "lang", "review_text", "crawled_at",
]

MONTHS = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|"
          r"Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
DATE_RE = re.compile(rf"\b{MONTHS}\.?\s+\d{{1,2}},\s+\d{{4}}\b")

# 오래된순 정렬을 URL로 시도할 후보. 적용 여부는 날짜로 직접 검증한다.
URL_SORT_CANDIDATES = ["sort=oldest", "sort_order=oldest", "sortBy=oldest", "order=oldest"]
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LOWER = "abcdefghijklmnopqrstuvwxyz"

# 리뷰 카드 하나에서 본문, 별점 후보, 날짜 후보를 한 번에 꺼내는 스크립트
CARD_JS = """
const card = arguments[0];
const textNode = card.querySelector(
  "[data-testid='reviewText'] .Formatted, [data-testid='reviewText'], .ReviewText__content");
const text = textNode ? (textNode.innerText || textNode.textContent || "") : "";
const ratings = [];
for (const n of card.querySelectorAll(
    ".RatingStars[aria-label], [aria-label*='rating' i], [aria-label*='star' i]")) {
  ratings.push(n.getAttribute("aria-label"));
}
const dateLinks = [];
for (const a of card.querySelectorAll("a[href*='/review/show/']")) {
  const t = (a.innerText || "").trim();
  if (t) dateLinks.push(t);
}
const shelves = [];
for (const a of card.querySelectorAll("a[href*='shelf']")) {
  const t = (a.innerText || "").trim();
  if (t && t.length <= 60 && !shelves.includes(t)) shelves.push(t);
}
let meta = card.innerText || "";
if (text) meta = meta.replace(text, " ");
return {text: text, ratings: ratings, dateLinks: dateLinks, shelves: shelves, meta: meta};
"""

CARDS_FALLBACK_JS = """
const nodes = document.querySelectorAll("[data-testid='reviewText'], .ReviewText__content");
return [...new Set([...nodes].map(e => e.closest("article") || e))];
"""


# ── 2. 보조 함수 ─────────────────────────────────────────
def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def key_for(text):
    return clean(unicodedata.normalize("NFKC", text or "")).casefold()


def detect_lang(text):
    if len(text) < MIN_CHARS_FOR_LANG:
        return "short"
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


def parse_rating(labels):
    patterns = (
        r"\b([1-5])\s*(?:out of|/)\s*5\b",
        r"\brating\s*:?\s*([1-5])\b",
        r"\b([1-5])\s*stars?\b",
    )
    for label in labels or []:
        value = clean(label).casefold()
        for pattern in patterns:
            match = re.search(pattern, value)
            if match:
                return match.group(1)
    return ""


def parse_date(raw):
    """'March 5, 2012' 같은 문자열을 '2012-03-05'로 바꾼다. 실패하면 빈칸."""
    raw = clean(raw).replace(".", "").replace("Sept ", "Sep ")
    for fmt in ("%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def find_date(info):
    """리뷰 링크 텍스트를 먼저 보고, 없으면 카드의 본문 외 영역에서 날짜를 찾는다."""
    for candidate in info.get("dateLinks") or []:
        match = DATE_RE.search(candidate)
        if match:
            return match.group(0)
    match = DATE_RE.search(info.get("meta") or "")
    return match.group(0) if match else ""


def get_cards(driver):
    cards = driver.find_elements(By.CSS_SELECTOR, "article.ReviewCard")
    return cards or driver.execute_script(CARDS_FALLBACK_JS)


def expand_card(driver, card):
    """카드 안의 '더 보기' 버튼만 누른다. (페이지 하단 '리뷰 더 보기'와 구분)"""
    try:
        for button in card.find_elements(By.TAG_NAME, "button"):
            label = clean(button.text).casefold()
            if label in {"show more", "read more", "continue reading"} and button.is_displayed():
                driver.execute_script("arguments[0].click();", button)
                time.sleep(0.1)
    except (StaleElementReferenceException, WebDriverException):
        pass


def find_load_more(driver):
    """'Show more reviews'의 바깥쪽 <button>을 찾는다.
    (Goodreads는 data-testid='loadMore'를 버튼이 아니라 안쪽 글자 span에 붙여 둔다)"""
    xpaths = [
        "//button[.//*[@data-testid='loadMore']]",
        "//button[contains(translate(normalize-space(.), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ',"
        " 'abcdefghijklmnopqrstuvwxyz'), 'show more reviews')]",
    ]
    for xpath in xpaths:
        for element in driver.find_elements(By.XPATH, xpath):
            try:
                if element.is_displayed() and element.is_enabled():
                    return element
            except StaleElementReferenceException:
                continue
    return None


def page_signature(driver):
    """현재 페이지 맨 위 리뷰의 날짜+본문 앞부분. 페이지가 바뀌었는지 판단하는 데 쓴다.
    (Goodreads의 'Show more reviews'는 리뷰를 이어 붙이지 않고 다음 30개로 페이지를 바꾼다)"""
    cards = get_cards(driver)
    if not cards:
        return ""
    try:
        info = driver.execute_script(CARD_JS, cards[0])
    except (StaleElementReferenceException, WebDriverException):
        return ""
    return find_date(info) + "|" + key_for(info.get("text"))[:200]


def wait_page_change(driver, before, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(0.5)
        now = page_signature(driver)
        if now and now != before:
            time.sleep(PAUSE_AFTER_LOAD)
            return True
    return False


LOAD_FAIL_COUNT = 0


def report_load_fail(driver, button, before):
    """더보기 실패 시 원인을 알 수 있도록 상태를 출력하고 화면을 캡처한다."""
    global LOAD_FAIL_COUNT
    LOAD_FAIL_COUNT += 1
    shot = OUT_DIR / f"loadmore_fail_{LOAD_FAIL_COUNT}.png"
    try:
        driver.save_screenshot(str(shot))
    except WebDriverException:
        shot = "(캡처 실패)"
    dialogs = driver.find_elements(By.CSS_SELECTOR, "[role='dialog'], .Overlay, .Modal")
    dialog_text = ""
    for d in dialogs:
        try:
            if d.is_displayed():
                dialog_text = clean(d.text)[:120]
                break
        except StaleElementReferenceException:
            continue
    try:
        button_note = "예 - " + clean(button.text) if button is not None else "아니오"
    except (StaleElementReferenceException, WebDriverException):
        button_note = "예 (화면이 바뀌어 글자는 읽지 못함)"
    print("  [더보기 실패 진단]")
    print(f"   버튼 찾음: {button_note}")
    print(f"   맨 위 리뷰 날짜: 클릭 전 {before.split('|')[0] or '?'} → 지금 {page_signature(driver).split('|')[0] or '?'}")
    print(f"   열려 있는 창(로그인 창 등): {dialog_text or '없음'}")
    print(f"   현재 주소: {driver.current_url}")
    print(f"   화면 캡처: {shot}")


def click_load_more(driver):
    """버튼을 화면 가운데로 옮겨 일반 클릭 → 안 되면 자바스크립트 클릭. 둘 다 실패하면 진단."""
    before = page_signature(driver)
    button = find_load_more(driver)
    if button is None:
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")  # 맨 아래로 내려 다시 찾기
        time.sleep(2)
        button = find_load_more(driver)
    if button is None:
        report_load_fail(driver, None, before)
        return False

    for how in ("normal", "js"):
        try:
            driver.execute_script("arguments[0].scrollIntoView({block:'center'});", button)
            time.sleep(0.6)
            if how == "normal":
                button.click()
            else:
                driver.execute_script("arguments[0].click();", button)
        except (ElementClickInterceptedException, StaleElementReferenceException, WebDriverException):
            button = find_load_more(driver) or button
            continue
        if wait_page_change(driver, before, WAIT_SECONDS):
            return True
        button = find_load_more(driver) or button
    report_load_fail(driver, button, before)
    return False


# ── 3. 오래된순 정렬 자동 적용 ──────────────────────────
def wait_for_cards(driver, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if get_cards(driver):
            time.sleep(1.5)
            return True
        time.sleep(0.5)
    return False


def first_dates(driver, n=10):
    """화면 맨 위 리뷰 n개의 날짜를 읽는다."""
    dates = []
    for card in get_cards(driver)[:n]:
        try:
            info = driver.execute_script(CARD_JS, card)
        except (StaleElementReferenceException, WebDriverException):
            continue
        d = parse_date(find_date(info))
        if d:
            dates.append(d)
    return dates


def looks_oldest(dates, baseline):
    """날짜가 오름차순이고, 기본 정렬보다 더 이른 날짜가 맨 위에 오면 오래된순으로 본다."""
    if len(dates) < 5 or dates != sorted(dates):
        return False
    return not baseline or min(dates) <= min(baseline)


def with_param(url, param):
    return url + ("&" if "?" in url else "?") + param


def xpath_has_text(word):
    return f"contains(translate(normalize-space(.), '{UPPER}', '{LOWER}'), '{word}')"


def click_js(driver, element):
    driver.execute_script("arguments[0].scrollIntoView({block:'center'}); arguments[0].click();", element)
    time.sleep(1.0)


def choose_on_screen(driver, word):
    """화면에 보이는 선택지 중 word가 들어간 짧은 항목(라디오 라벨 등)을 찾아 누른다."""
    xpath = (f"//*[self::option or self::button or self::label or self::a or self::li or self::span]"
             f"[{xpath_has_text(word)}]")
    for element in driver.find_elements(By.XPATH, xpath):
        try:
            if len(clean(element.text or element.get_attribute("textContent"))) > 40:
                continue
            if element.tag_name.lower() == "option":
                driver.execute_script(
                    "const o = arguments[0]; o.selected = true;"
                    "o.parentElement.dispatchEvent(new Event('change', {bubbles: true}));", element)
                time.sleep(1.0)
                return True
            if element.is_displayed():
                click_js(driver, element)
                return True
        except (StaleElementReferenceException, WebDriverException):
            continue
    return False


def press_apply(driver):
    xpath = (f"//button[{xpath_has_text('apply')} or {xpath_has_text('done')} "
             f"or {xpath_has_text('show results')}]")
    for button in driver.find_elements(By.XPATH, xpath):
        try:
            if button.is_displayed():
                click_js(driver, button)
                time.sleep(4)  # 필터 적용 후 리뷰 목록이 새로 그려질 때까지 대기
                return
        except (StaleElementReferenceException, WebDriverException):
            continue


def try_ui_sort(driver):
    """Filters 창을 열어 Sort order = Oldest first, Language = English를 고르고 Apply.
    돌려주는 값: (오래된순 선택 여부, English 선택 여부)"""
    xpath = f"//button[{xpath_has_text('filter')} or {xpath_has_text('sort')}]"
    for button in driver.find_elements(By.XPATH, xpath):
        try:
            if not button.is_displayed():
                continue
            click_js(driver, button)
            if choose_on_screen(driver, "oldest"):
                english = choose_on_screen(driver, "english")
                press_apply(driver)
                return True, english
            driver.find_element(By.TAG_NAME, "body").send_keys("\ue00c")  # Esc로 창 닫기
            time.sleep(0.5)
        except (StaleElementReferenceException, WebDriverException):
            continue
    return False, False


def apply_oldest_sort(driver):
    """Filters 창 방식 → URL 방식 순서로 시도하고, 날짜로 검증된 방법을 돌려준다."""
    url = BOOK["reviews_url"]
    driver.get(url)
    if not wait_for_cards(driver):
        print("리뷰가 보이지 않습니다. 로그인이 필요하면 브라우저에서 직접 로그인해 주세요.")
        print("(로그인, CAPTCHA, 접근 제한은 자동으로 우회하지 않습니다)")
        input("리뷰가 보이면 Enter: ")
        wait_for_cards(driver)
    baseline = first_dates(driver)
    print(f"기본 정렬 맨 위 날짜: {baseline[:5] or '읽지 못함'}")

    picked, english = try_ui_sort(driver)
    if picked:
        wait_for_cards(driver)
        dates = first_dates(driver)
        lang_note = "Language=English" if english else "언어 필터 선택 실패(전체 언어)"
        if looks_oldest(dates, baseline):
            return f"Filters 창: Oldest first + {lang_note}", baseline
        if not baseline and not dates:
            return f"Filters 창: Oldest first + {lang_note} (날짜를 읽지 못해 검증 못함)", baseline
        print(f"Filters 창에서 선택했지만 맨 위 날짜가 오름차순이 아님: {dates[:5]}")
    else:
        print("Filters 창: Oldest first 선택지를 찾지 못함")

    for param in URL_SORT_CANDIDATES:
        driver.get(with_param(url, param))
        if wait_for_cards(driver) and looks_oldest(first_dates(driver), baseline):
            return f"URL 파라미터 ?{param} (언어 필터 없음)", baseline
        print(f"URL ?{param}: 적용 안 됨")

    driver.get(url)
    wait_for_cards(driver)
    return "실패 → 기본 정렬로 수집 (날짜는 기록하므로 나중에 날짜순 정렬 가능)", baseline


# ── 4. 결과 요약 ─────────────────────────────────────────
def write_summary(stop_reason, sort_method, baseline):
    with OUT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    dates = [r["review_date"] for r in rows if r["review_date"]]
    ordered_pairs = sum(1 for a, b in zip(dates, dates[1:]) if a <= b)
    years = Counter(d[:4] for d in dates)
    langs = Counter(r["lang"] for r in rows)  # noqa
    ratings = Counter(r["star_rating"] or "없음" for r in rows)
    shelf_counts = Counter(t.casefold() for r in rows for t in (r.get("shelves") or "").split(";") if t)

    lines = [
        f"=== 파일럿 결과: {BOOK['title']} ===",
        f"실행 시각: {datetime.now():%Y-%m-%d %H:%M}",
        f"오래된순 정렬 적용 방법: {sort_method}",
        f"기본 정렬 맨 위 날짜(비교용): {', '.join(baseline[:5]) or '읽지 못함'}",
        f"수집 종료 이유: {stop_reason}",
        "",
        f"[3] 수집 건수: 전체 {len(rows):,} / 영어 {langs.get('en', 0):,} (목표 {TARGET_ENGLISH:,})",
        f"[1] 날짜를 읽은 리뷰: {len(dates):,} / {len(rows):,}",
    ]
    if dates:
        lines += [
            f"    가장 이른 날짜: {min(dates)} / 가장 늦은 날짜: {max(dates)}",
            f"[2] 수집 순서대로 날짜가 같거나 증가한 비율: "
            f"{ordered_pairs / max(len(dates) - 1, 1):.1%}  (100%에 가까우면 오래된순 정렬이 적용된 것)",
            "[4] 리뷰 작성 연도 분포:",
        ]
        lines += [f"    {year}: {count:,}" for year, count in sorted(years.items())]
    lines += [
        "언어 분포 (상위 5개): " + ", ".join(f"{k} {v:,}" for k, v in langs.most_common(5)),
        "별점 분포: " + ", ".join(f"{k} {v:,}" for k, v in sorted(ratings.items())),
        f"책장 태그가 있는 리뷰: {sum(1 for r in rows if r.get('shelves')):,} / {len(rows):,}",
        "자주 나온 책장 태그 (상위 15개): " + (", ".join(f"{k} {v:,}" for k, v in shelf_counts.most_common(15)) or "없음"),
    ]
    text = "\n".join(lines)
    SUMMARY_TXT.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\n요약 저장: {SUMMARY_TXT}")


# ── 5. 실행 ─────────────────────────────────────────────
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[파일럿] {BOOK['title']} 리뷰를 오래된순으로 수집합니다.")
    print(f"목표: 영어 리뷰 {TARGET_ENGLISH:,}건 / 저장: {OUT_CSV}")

    options = webdriver.ChromeOptions()
    options.add_argument("--start-maximized")
    options.add_argument("--lang=en-US")
    driver = webdriver.Chrome(options=options)

    seen = set()
    count = 0
    english = 0
    failed_loads = 0
    stop_reason = "알 수 없음"
    sort_method = "시도 전 중단"
    baseline = []
    last_date = ""

    try:
        sort_method, baseline = apply_oldest_sort(driver)
        print(f"\n정렬: {sort_method}\n")

        with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()

            while english < TARGET_ENGLISH:
                cards = get_cards(driver)  # 페이지가 바뀔 때마다 새 30개 (중복은 seen으로 거름)
                for card in cards:
                    expand_card(driver, card)
                    try:
                        info = driver.execute_script(CARD_JS, card)
                    except (StaleElementReferenceException, WebDriverException):
                        continue
                    text = clean(info.get("text"))
                    text = clean(re.sub(r"\s*(show more|show less|read more)\s*$", "", text, flags=re.I))
                    if not text:
                        continue
                    raw_date = find_date(info)
                    k = (key_for(text), raw_date)
                    if k in seen:
                        continue
                    seen.add(k)
                    lang = detect_lang(text)
                    count += 1
                    english += lang == "en"
                    last_date = parse_date(raw_date)
                    writer.writerow({
                        "collect_order": count,
                        "book_title": BOOK["title"],
                        "series": BOOK["series"],
                        "book_no": BOOK["book_no"],
                        "first_published_year": BOOK["year"],
                        "review_date": last_date,
                        "review_date_raw": raw_date,
                        "star_rating": parse_rating(info.get("ratings")),
                        "shelves": ";".join(info.get("shelves") or []),
                        "lang": lang,
                        "review_text": text,
                        "crawled_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    })
                    if english >= TARGET_ENGLISH:
                        break
                f.flush()
                print(f"영어 {english:,}/{TARGET_ENGLISH:,} (전체 {count:,}) | "
                      f"마지막 리뷰 날짜: {last_date or '읽지 못함'}", flush=True)

                if english >= TARGET_ENGLISH:
                    stop_reason = f"목표 영어 리뷰 {TARGET_ENGLISH:,}건 도달"
                    break
                if click_load_more(driver):
                    failed_loads = 0
                    continue
                failed_loads += 1
                if failed_loads >= MAX_FAILED_LOADS:
                    stop_reason = "더보기 버튼이 더 이상 리뷰를 불러오지 않음 (불러올 수 있는 끝)"
                    break
                time.sleep(3)
    except KeyboardInterrupt:
        stop_reason = "사용자가 중단 (Ctrl+C)"
    except WebDriverException as exc:
        stop_reason = f"브라우저 오류: {getattr(exc, 'msg', exc)}"
    finally:
        try:
            driver.quit()
        except WebDriverException:
            pass

    if OUT_CSV.exists():
        write_summary(stop_reason, sort_method, baseline)


if __name__ == "__main__":
    main()
