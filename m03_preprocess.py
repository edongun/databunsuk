"""
[전처리] 수집 원본(all_books.csv) → 분석용 5만 건 (책별 균형)

처리 순서 (단계마다 남은 건수를 기록해 보고서에 그대로 쓸 수 있게 함)
  1. 빈 본문 제거
  2. 출간일 기준으로 pre_release 다시 계산 (출간일을 고치면 여기만 바꾸면 됨)
  3. 출간 전 리뷰 분리 → 따로 저장 (분석용 보조 데이터)
  4. 비영어 제거: 언어 판별 결과가 'en'인 것만 남김 (20자 미만은 'short'로 판별되어 함께 제외)
  5. 중복 제거: 대소문자·공백을 통일한 본문이 같으면 가장 이른 리뷰 하나만 남김 (책이 달라도 중복으로 봄)
  6. 책별 균형 추출: 17권에서 같은 수씩, 출간 후 가장 이른 리뷰부터 (합계 50,000건)

실행: python m03_preprocess.py
입력: data/raw/all_books.csv
결과: data/processed/reviews_50k.csv, data/processed/pre_release_reviews.csv, data/processed/preprocess_log.txt
"""

import re
import unicodedata
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "data" / "raw" / "all_books.csv"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_MAIN = OUT_DIR / "reviews_50k.csv"
OUT_PRE = OUT_DIR / "pre_release_reviews.csv"
OUT_LOG = OUT_DIR / "preprocess_log.txt"

TOTAL = 50_000

# 미국 초판 출간일. 기억에 의존한 값이므로 Goodreads에서 확인 후 틀리면 여기만 고치고 다시 실행
PUB_DATES = {
    "The Lightning Thief": "2005-06-28",
    "The Sea of Monsters": "2006-04-01",
    "The Titan's Curse": "2007-05-01",
    "The Battle of the Labyrinth": "2008-05-06",
    "The Last Olympian": "2009-05-05",
    "The Lost Hero": "2010-10-12",
    "The Son of Neptune": "2011-10-04",
    "The Mark of Athena": "2012-10-02",
    "The House of Hades": "2013-10-08",
    "The Blood of Olympus": "2014-10-07",
    "The Hidden Oracle": "2016-05-03",
    "The Dark Prophecy": "2017-05-02",
    "The Burning Maze": "2018-05-01",
    "The Tyrant's Tomb": "2019-09-24",
    "The Tower of Nero": "2020-10-06",
    "The Chalice of the Gods": "2023-09-26",
    "Wrath of the Triple Goddess": "2024-09-24",
}
BOOK_ORDER = list(PUB_DATES)

log_lines = []


def log(message):
    print(message)
    log_lines.append(message)


def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.sub(r"\s+", " ", text).strip()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_CSV, encoding="utf-8-sig", dtype={"review_date": str, "shelves": str})
    log(f"0. 원본: {len(df):,}건")

    # 1. 빈 본문
    df = df[df["review_text"].fillna("").str.strip() != ""].copy()
    log(f"1. 빈 본문 제거 후: {len(df):,}건")

    # 2. pre_release 다시 계산
    df["pub_date"] = df["book_title"].map(PUB_DATES)
    missing = df["pub_date"].isna().sum()
    if missing:
        raise ValueError(f"출간일이 없는 책이 있습니다: {df.loc[df['pub_date'].isna(), 'book_title'].unique()}")
    df["pre_release"] = (df["review_date"] < df["pub_date"]).astype(int)

    # 3. 출간 전 리뷰 분리
    pre = df[df["pre_release"] == 1].copy()
    df = df[df["pre_release"] == 0].copy()
    log(f"2. 출간 전 리뷰 분리: 출간 전 {len(pre):,}건 (따로 저장) / 출간 후 {len(df):,}건")

    # 4. 비영어 (+ 20자 미만 'short')
    lang_counts = df["lang"].value_counts()
    df = df[df["lang"] == "en"].copy()
    log(f"3. 비영어·짧은 글 제거 후: {len(df):,}건 "
        f"(제외: short {lang_counts.get('short', 0):,}, 기타 언어 {lang_counts.drop(['en', 'short'], errors='ignore').sum():,})")

    # 5. 중복 (책이 달라도 같은 본문이면 중복, 가장 이른 것만 남김)
    df["text_norm"] = df["review_text"].map(normalize_text)
    df = df.sort_values(["review_date", "book_title", "collect_order"])
    before = len(df)
    dup_same_book = df.duplicated(["book_title", "text_norm"]).sum()
    df = df.drop_duplicates("text_norm", keep="first")
    log(f"4. 중복 제거 후: {len(df):,}건 (제거 {before - len(df):,}건, 그중 같은 책 안 중복 {dup_same_book:,}건)")

    # 6. 책별 균형 추출: 출간 후 가장 이른 리뷰부터
    per_book, extra = divmod(TOTAL, len(BOOK_ORDER))
    available = df.groupby("book_title").size()
    log(f"5. 책별 사용 가능 건수: 최소 {available.min():,} ({available.idxmin()}) / 최대 {available.max():,}")
    parts = []
    for i, title in enumerate(BOOK_ORDER):
        n = per_book + (1 if i < extra else 0)
        book = df[df["book_title"] == title].sort_values(["review_date", "collect_order"])
        if len(book) < n:
            raise ValueError(f"{title}: 사용 가능 {len(book):,}건 < 필요 {n:,}건")
        parts.append(book.head(n))
    out = pd.concat(parts, ignore_index=True)
    log(f"6. 책별 균형 추출: {len(out):,}건 (책당 {per_book:,}~{per_book + (1 if extra else 0):,}건, 출간 후 가장 이른 리뷰부터)")

    # 결과 저장
    out.insert(0, "review_id", range(1, len(out) + 1))
    keep = ["review_id", "book_title", "series", "book_no", "first_published_year", "pub_date",
            "review_date", "star_rating", "shelves", "review_text", "crawled_at"]
    out[keep].to_csv(OUT_MAIN, index=False, encoding="utf-8-sig")
    pre_keep = [c for c in keep if c != "review_id"] + ["lang", "text_expanded"]
    pre.sort_values(["book_title", "review_date"])[pre_keep].to_csv(OUT_PRE, index=False, encoding="utf-8-sig")

    # 검증
    assert out["review_text"].map(normalize_text).duplicated().sum() == 0
    log("")
    log("=== 결과 검증 ===")
    log(f"중복 본문: {out['review_text'].map(normalize_text).duplicated().sum()}건 / 빈 본문: "
        f"{(out['review_text'].str.strip() == '').sum()}건 / 출간 전 리뷰: {(out['review_date'] < out['pub_date']).sum()}건")
    log("")
    log("=== 책별 최종 데이터 ===")
    for title in BOOK_ORDER:
        b = out[out["book_title"] == title]
        log(f"{title:<28} {len(b):>5,}건 | {b['review_date'].min()} ~ {b['review_date'].max()} | "
            f"출간 후 {(pd.Timestamp(b['review_date'].max()) - pd.Timestamp(PUB_DATES[title])).days:>5,}일까지")
    log("")
    log(f"저장: {OUT_MAIN.relative_to(BASE_DIR)} ({len(out):,}건)")
    log(f"저장: {OUT_PRE.relative_to(BASE_DIR)} (출간 전 리뷰 {len(pre):,}건, 비영어·중복 포함 원본 그대로)")
    OUT_LOG.write_text("\n".join(log_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
