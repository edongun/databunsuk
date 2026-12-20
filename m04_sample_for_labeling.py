"""
[라벨링 표본 추출] reviews_50k.csv → 라벨링용 2,040건 (책당 120건)

뽑는 방법
  - 17권에서 120건씩 똑같이 뽑는다.
  - 별점별 할당량을 정해, 드문 낮은 별점(1~2점)을 일부러 더 많이 뽑는다.
    무작위로 뽑으면 1점이 전체의 0.5%뿐이라 부정 리뷰를 모델이 거의 배우지 못하기 때문.
    (별점은 라벨이 아니라 '부정 리뷰가 있을 법한 곳'을 고르는 데만 쓴다)
  - 어떤 별점의 리뷰가 할당량보다 적으면, 모자란 만큼 다음 순서의 별점에서 채운다.
  - 2,000자를 넘는 리뷰(전체의 약 4%)는 라벨링 부담과 모델 입력 길이를 고려해 표본에서 뺀다.
  - 라벨링 시트에는 별점을 넣지 않는다. 별점을 보면 본문이 아니라 별점으로 판단하게 되기 때문.
    (review_id로 원본과 다시 연결할 수 있음)
  - 순서를 섞어서 책 순서대로 라벨링하며 생기는 치우침을 줄인다.

실행: python m04_sample_for_labeling.py
입력: data/processed/reviews_50k.csv
결과: data/labeling/labeling_sheet.csv (라벨링용), data/labeling/sample_info.csv (별점 등 원본 정보)
"""

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
IN_CSV = BASE_DIR / "data" / "processed" / "reviews_50k.csv"
OUT_DIR = BASE_DIR / "data" / "labeling"
OUT_SHEET = OUT_DIR / "labeling_sheet.csv"
OUT_INFO = OUT_DIR / "sample_info.csv"

SEED = 42
PER_BOOK = 120
MAX_CHARS = 2000
# 별점별 할당량 (0 = 별점 없음). 합계 120
QUOTA = {1: 15, 2: 25, 3: 35, 4: 20, 5: 20, 0: 5}
# 할당량이 모자랄 때 채우는 순서: 낮은 별점 → 높은 별점
FILL_ORDER = [1, 2, 3, 0, 4, 5]


def sample_book(book):
    picked = []
    shortage = 0
    for star in FILL_ORDER:
        pool = book[book["star"] == star]
        n = min(QUOTA[star], len(pool))
        shortage += QUOTA[star] - n
        picked.append(pool.sample(n=n, random_state=SEED))
    taken = pd.concat(picked)
    if shortage:
        rest = book.drop(taken.index)
        # 모자란 만큼 낮은 별점부터 순서대로 채움
        for star in FILL_ORDER:
            if shortage == 0:
                break
            pool = rest[rest["star"] == star]
            n = min(shortage, len(pool))
            taken = pd.concat([taken, pool.sample(n=n, random_state=SEED)])
            shortage -= n
    return taken


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_CSV, encoding="utf-8-sig")
    df["star"] = df["star_rating"].fillna(0).astype(int)
    df["text_len"] = df["review_text"].str.len()
    pool = df[df["text_len"] <= MAX_CHARS]
    print(f"표본 후보: {len(pool):,}건 (2,000자 초과 {len(df) - len(pool):,}건 제외)")

    parts = [sample_book(pool[pool["book_title"] == title]) for title in df["book_title"].unique()]
    sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "label_id", range(1, len(sample) + 1))

    sheet = sample[["label_id", "review_id", "book_title", "review_text"]].copy()
    sheet["label"] = ""        # 최종 라벨 (본인이 확정): 긍정 / 부정 / 중립 / 관계없음
    sheet["ai_label"] = ""     # AI 1차 라벨 (사용했다면)
    sheet["memo"] = ""         # 판단이 애매했던 이유 등
    sheet.to_csv(OUT_SHEET, index=False, encoding="utf-8-sig")
    sample[["label_id", "review_id", "book_title", "series", "book_no", "review_date",
            "star_rating", "shelves", "text_len"]].to_csv(OUT_INFO, index=False, encoding="utf-8-sig")

    print(f"라벨링 표본: {len(sample):,}건 (책당 {PER_BOOK}건)")
    table = pd.crosstab(sample["book_title"], sample["star"]).loc[df["book_title"].unique()]
    table.columns = [f"{c}점" if c else "없음" for c in table.columns]
    print(table.to_string())
    print("\n별점 분포 (표본 vs 5만 건):")
    for star in [1, 2, 3, 4, 5, 0]:
        name = f"{star}점" if star else "없음"
        print(f"  {name}: 표본 {(sample['star'] == star).mean():6.1%} | 5만 건 {(df['star'] == star).mean():6.1%}")
    print(f"\n저장: {OUT_SHEET.relative_to(BASE_DIR)}\n저장: {OUT_INFO.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
