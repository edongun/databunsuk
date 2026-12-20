"""
[라벨링 결과 정리] 검수를 마친 labeling_final.csv → 보고서용 숫자 + 학습용 파일

최종 라벨 정하는 법
  - 본인이 검수한 리뷰: 본인 라벨 (label_source = human)
  - 검수하지 않은 리뷰: AI 1차 라벨 (label_source = ai)  ← USE_AI_FOR_UNREVIEWED = True일 때
  - 보고서에는 검수 건수와 AI 라벨 사용 건수를 그대로 밝힌다.

1. 보고서용 숫자 (라벨링 절에 그대로 사용)
   - 최종 라벨 분포, AI 1차 라벨과 본인 최종 라벨의 일치율 (전체 / 확신도별 / 책별)
   - AI 라벨 → 최종 라벨 혼동표 (어떤 라벨을 주로 고쳤는지)
2. 학습용 파일: 수업 예제 데이터(ratings_train.txt)와 같은 형식
   - 탭으로 구분한 id, document, label 세 열
   - label 숫자: 0 부정, 1 긍정, 2 중립, 3 관계없음 (수업 데이터의 0=부정, 1=긍정과 뜻을 맞춤)
   - labeled_all.txt: 수업 KOELECTRA-Finetune.py에 넣을 파일 (수업 코드가 직접 8:2로 나눔)
   - labeled_train.txt / labeled_test.txt: 라벨 비율을 유지한 8:2 분리본 (참고용, seed 42)

실행: python m07_label_summary.py
입력: data/labeling/labeling_final.csv (m06_label_review.html에서 내보낸 파일), data/labeling/sample_info.csv
결과: data/labeling/label_summary.txt, data/labeling/ai_vs_final.csv, data/labeling/labeling_merged.csv,
      data/labeling/labeled_all.txt, data/labeling/labeled_train.txt, data/labeling/labeled_test.txt
"""

import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
LABEL_DIR = BASE_DIR / "data" / "labeling"
FINAL_CSV = LABEL_DIR / "labeling_final.csv"
INFO_CSV = LABEL_DIR / "sample_info.csv"
SUMMARY_TXT = LABEL_DIR / "label_summary.txt"
CONFUSION_CSV = LABEL_DIR / "ai_vs_final.csv"
OUT_ALL = LABEL_DIR / "labeled_all.txt"
OUT_TRAIN = LABEL_DIR / "labeled_train.txt"
OUT_TEST = LABEL_DIR / "labeled_test.txt"

LABEL_TO_ID = {"부정": 0, "긍정": 1, "중립": 2, "관계없음": 3}
LABELS = list(LABEL_TO_ID)
BOOK_ORDER = [
    "The Lightning Thief", "The Sea of Monsters", "The Titan's Curse", "The Battle of the Labyrinth",
    "The Last Olympian", "The Lost Hero", "The Son of Neptune", "The Mark of Athena", "The House of Hades",
    "The Blood of Olympus", "The Hidden Oracle", "The Dark Prophecy", "The Burning Maze", "The Tyrant's Tomb",
    "The Tower of Nero", "The Chalice of the Gods", "Wrath of the Triple Goddess",
]
USE_AI_FOR_UNREVIEWED = True   # 검수하지 않은 리뷰에 AI 1차 라벨을 쓸지 (False면 검수한 것만 사용)
MERGED_CSV = LABEL_DIR / "labeling_merged.csv"   # 최종 라벨과 출처(human/ai)를 함께 저장
TEST_RATIO = 0.2
SEED = 42

lines = []


def log(text=""):
    print(text)
    lines.append(text)


def to_tsv(df, path):
    out = pd.DataFrame({
        "id": df["review_id"].astype(int),
        # 탭과 줄바꿈이 있으면 TSV가 깨지므로 공백으로 바꿈
        "document": df["review_text"].map(lambda t: re.sub(r"[\t\r\n]+", " ", str(t)).strip()),
        "label": df["label"].map(LABEL_TO_ID).astype(int),
    })
    out.to_csv(path, sep="\t", index=False, encoding="utf-8")


def main():
    # 검수 결과(labeling_final.csv)가 없으면 AI 1차 라벨 시트를 그대로 사용 (모든 라벨 출처 = ai)
    src = FINAL_CSV if FINAL_CSV.exists() else LABEL_DIR / "labeling_sheet_ai.csv"
    log(f"입력 파일: {src.name}")
    df = pd.read_csv(src, encoding="utf-8-sig")
    if "label" not in df:
        df["label"] = ""
    df["label"] = df["label"].fillna("").astype(str).str.strip()
    df["ai_label"] = df.get("ai_label", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    reviewed = df["label"].isin(LABELS)
    df["human_label"] = df["label"].where(reviewed, "")
    df["label_source"] = "human"
    if USE_AI_FOR_UNREVIEWED:
        use_ai = ~reviewed & df["ai_label"].isin(LABELS)
        df.loc[use_ai, "label"] = df.loc[use_ai, "ai_label"]
        df.loc[use_ai, "label_source"] = "ai"
    df = df[df["label"].isin(LABELS)].copy()
    if INFO_CSV.exists():
        info = pd.read_csv(INFO_CSV, encoding="utf-8-sig")[["label_id", "star_rating", "review_date"]]
        df = df.merge(info, on="label_id", how="left")

    n_human = (df["label_source"] == "human").sum()
    n_ai = (df["label_source"] == "ai").sum()
    log("=== 라벨 출처 ===")
    log(f"  본인 검수: {n_human:,}건 / AI 1차 라벨 그대로 사용: {n_ai:,}건 / 합계 {len(df):,}건")
    if "ai_confidence" in df and n_human:
        conf = df.loc[df["label_source"] == "human", "ai_confidence"].value_counts()
        log("  검수한 리뷰의 AI 확신도: " + ", ".join(f"{k} {v:,}건" for k, v in conf.items()))
    log("")
    log(f"=== 최종 라벨 ({len(df):,}건) ===")
    for label in LABELS:
        n = (df["label"] == label).sum()
        log(f"  {label:<5} {n:>5,}건 ({n / len(df):.1%})")
    log("  ※ 라벨링 표본은 낮은 별점을 일부러 많이 뽑았으므로, 이 비율은 실제 독자 반응 비율이 아님")

    if "ai_label" in df:
        has_ai = df[(df["label_source"] == "human") & df["ai_label"].isin(LABELS)]  # 본인이 검수한 것만 비교
        agree = (has_ai["ai_label"] == has_ai["label"])
        log("")
        log(f"=== AI 1차 라벨과 본인 검수 라벨 비교 (검수한 {len(has_ai):,}건 기준) ===")
        log(f"  전체 일치율: {agree.mean():.1%} ({agree.sum():,} / {len(has_ai):,}건), 고친 건수 {(~agree).sum():,}건")
        if "ai_confidence" in has_ai:
            for conf in ["높음", "낮음"]:
                part = has_ai[has_ai["ai_confidence"] == conf]
                if len(part):
                    log(f"  확신도 {conf}: 일치율 {(part['ai_label'] == part['label']).mean():.1%} ({len(part):,}건)")
        table = pd.crosstab(has_ai["ai_label"], has_ai["label"]).reindex(index=LABELS, columns=LABELS, fill_value=0)
        table.index.name, table.columns.name = "AI 라벨", "최종 라벨"
        table.to_csv(CONFUSION_CSV, encoding="utf-8-sig")
        log("  혼동표 (행: AI 라벨, 열: 최종 라벨)")
        for row in table.to_string().splitlines():
            log("    " + row)
        changed = has_ai[~agree].groupby(["ai_label", "label"]).size().sort_values(ascending=False).head(5)
        if len(changed):
            log("  가장 많이 고친 유형: " + ", ".join(f"{a}→{b} {n}건" for (a, b), n in changed.items()))

    log("")
    log("=== 책별 최종 라벨 분포 ===")
    by_book = pd.crosstab(df["book_title"], df["label"]).reindex(columns=LABELS, fill_value=0)
    by_book = by_book.reindex([b for b in BOOK_ORDER if b in by_book.index])  # 출간 순서
    for row in by_book.to_string().splitlines():
        log("  " + row)

    if "star_rating" in df:
        log("")
        log("=== 별점별 최종 라벨 분포 (별점과 본문 감정이 얼마나 다른지) ===")
        star = pd.crosstab(df["star_rating"].fillna(0).astype(int), df["label"], normalize="index")
        star = (star.reindex(columns=LABELS, fill_value=0) * 100).round(1)
        star.index = [f"{i}점" if i else "없음" for i in star.index]
        for row in star.to_string().splitlines():
            log("  " + row)

    keep = [c for c in ["label_id", "review_id", "book_title", "review_text", "ai_label", "ai_confidence",
                        "human_label", "label", "label_source", "memo"] if c in df]
    df[keep].to_csv(MERGED_CSV, index=False, encoding="utf-8-sig")

    # 학습/평가 분리: 라벨별로 같은 비율(8:2)
    test = df.groupby("label", group_keys=False).sample(frac=TEST_RATIO, random_state=SEED)
    train = df.drop(test.index)
    to_tsv(df, OUT_ALL)
    to_tsv(train.sample(frac=1, random_state=SEED), OUT_TRAIN)
    to_tsv(test.sample(frac=1, random_state=SEED), OUT_TEST)
    log("")
    log("=== 학습용 파일 (수업 데이터와 같은 형식: id, document, label / 탭 구분) ===")
    log(f"  라벨 숫자: {LABEL_TO_ID}")
    log(f"  전체 {len(df):,}건 → 학습 {len(train):,}건 / 평가 {len(test):,}건")
    log(f"  저장: {OUT_ALL.name}, {OUT_TRAIN.name}, {OUT_TEST.name}")
    SUMMARY_TXT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n요약 저장: {SUMMARY_TXT}")


if __name__ == "__main__":
    main()
