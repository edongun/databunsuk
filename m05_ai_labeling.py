"""
[AI 1차 라벨링] Gemini API로 labeling_sheet.csv 2,040건에 1차 라벨을 붙인다.

- 리뷰 20건씩 묶어 보내고, 리뷰마다 라벨 / 확신도(높음·낮음) / 한 줄 이유를 받는다.
- 최종 라벨이 아니다. 본인이 전부 확인해서 label 열을 확정해야 한다. (과제 조건)
- 중간에 멈추거나 무료 한도에 걸려도, 다시 실행하면 끝난 건은 건너뛰고 이어서 한다.
- 보고서의 'AI 활용 명시'를 위해 사용한 프롬프트와 모델 이름을 파일로 남긴다.

설치: pip install google-genai python-dotenv pandas
준비: 프로젝트 폴더의 .env 파일에 GEMINI_API_KEY=... (4주차에 만든 것)
실행: python m05_ai_labeling.py
입력: data/labeling/labeling_sheet.csv
결과: data/labeling/ai_labels.csv (AI 결과만), data/labeling/labeling_sheet_ai.csv (시트 + AI 결과),
      data/labeling/ai_labeling_prompt.txt (사용한 프롬프트와 설정)
"""

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types

# ── 1. 설정 ─────────────────────────────────────────────
MODEL_NAME = "gemini-3.1-flash-lite"   # 4주차 m06_ynat_host.py와 같은 모델
BATCH_SIZE = 20                         # 한 번에 보내는 리뷰 수
PAUSE_SECONDS = 4                       # 요청 사이 대기 (무료 등급 분당 한도 고려)
MAX_RETRIES = 4                         # 한 묶음 최대 재시도 횟수
QUOTA_WAIT = 65                         # 한도 초과(429) 시 대기 (초)

BASE_DIR = Path(__file__).resolve().parent
LABEL_DIR = BASE_DIR / "data" / "labeling"
SHEET_CSV = LABEL_DIR / "labeling_sheet.csv"
AI_CSV = LABEL_DIR / "ai_labels.csv"
MERGED_CSV = LABEL_DIR / "labeling_sheet_ai.csv"
PROMPT_TXT = LABEL_DIR / "ai_labeling_prompt.txt"

LABELS = ["긍정", "부정", "중립", "관계없음"]
CONFIDENCES = ["높음", "낮음"]

SYSTEM_PROMPT = """
당신은 영어 도서 리뷰의 감성을 분류하는 라벨링 보조자입니다.
각 리뷰는 Rick Riordan의 퍼시 잭슨 세계관 소설 중 한 권(book 필드)에 대해 Goodreads에 남겨진 영어 리뷰입니다.

[라벨] 반드시 다음 넷 중 하나를 고르세요.
- 긍정: 이 책을 전반적으로 좋게 평가함
- 부정: 이 책을 전반적으로 나쁘게 평가함
- 중립: 이 책에 대한 평가가 있으나 좋다/나쁘다 어느 한쪽으로 기울지 않음
        (장단점이 비슷하게 섞임, "괜찮았다", "무난했다", "기대만큼은 아니지만 나쁘지 않다")
- 관계없음: 이 책에 대한 평가 자체가 없음
        (줄거리 요약만 있음, 출판사·도서관 소개문, 읽기 계획이나 버디리드 공지,
         영상화 작품이나 다른 책 이야기만 있음, 평가 없는 개인 메모)

[판단 규칙]
1. 별점은 주어지지 않습니다. 본문만으로 판단하세요.
2. 결론을 우선합니다. "처음엔 지루했지만 결국 최고였다"는 긍정입니다.
3. 이 책(book)에 대한 평가를 봅니다. "시리즈는 좋지만 이번 권은 실망"은 부정입니다.
   시리즈나 작가에 대한 칭찬·비판만 있고 이 책을 따로 언급하지 않으면, 그 평가를 이 책에 대한 평가로 봅니다.
4. 팬덤식 과장 표현("작가를 증오한다", "결말 때문에 울었다", "내 마음을 부숴놓았다")은
   대부분 강한 몰입을 표현한 칭찬이므로, 문맥상 불만이 아니라면 긍정으로 봅니다.
5. 반어와 풍자는 문맥으로 판단합니다.
6. 줄거리 요약과 평가가 섞여 있으면 평가 부분으로 판단합니다.
7. 다른 작품(예: 해리포터)과 비교하는 경우에도 이 책을 어떻게 평가했는지로 판단합니다.

[확신도]
- 높음: 라벨이 명확함
- 낮음: 두 라벨 사이에서 고민되거나 판단할 문맥이 부족함

[이유]
판단 근거를 한국어로 20자 안팎으로 짧게 쓰세요.

[출력 형식]
JSON 배열만 출력하세요. 다른 설명은 쓰지 마세요.
각 원소는 {"id": 정수, "label": "긍정|부정|중립|관계없음", "confidence": "높음|낮음", "reason": "..."} 입니다.
입력의 모든 id에 대해 정확히 하나씩 답하세요.
""".strip()


# ── 2. 보조 함수 ─────────────────────────────────────────
def build_prompt(batch):
    items = [{"id": int(r.label_id), "book": r.book_title, "review": r.review_text} for r in batch.itertuples()]
    return "다음 리뷰들을 라벨링하세요.\n" + json.dumps(items, ensure_ascii=False)


def parse_response(text, expected_ids):
    """응답 JSON을 읽고, 모든 id에 올바른 라벨이 있는지 검사한다."""
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    data = json.loads(clean)
    if isinstance(data, dict):  # {"results": [...]}처럼 감싸서 줄 때
        data = next((v for v in data.values() if isinstance(v, list)), [])
    results = {}
    for item in data:
        label_id = int(item["id"])
        label = str(item.get("label", "")).strip()
        if label not in LABELS:
            raise ValueError(f"id {label_id}: 허용되지 않은 라벨 '{label}'")
        confidence = str(item.get("confidence", "")).strip()
        results[label_id] = {
            "label_id": label_id,
            "ai_label": label,
            "ai_confidence": confidence if confidence in CONFIDENCES else "낮음",
            "ai_reason": str(item.get("reason", "")).strip()[:200],
        }
    missing = sorted(set(expected_ids) - set(results))
    if missing:
        raise ValueError(f"응답에 빠진 id: {missing}")
    return [results[i] for i in expected_ids]


def is_quota_error(exc):
    text = f"{getattr(exc, 'code', '')} {exc}"
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "quota" in text.casefold()


def save_prompt_record():
    PROMPT_TXT.write_text(
        f"모델: {MODEL_NAME}\n온도(temperature): 0\n묶음 크기: {BATCH_SIZE}건\n"
        f"기록 시각: {datetime.now():%Y-%m-%d %H:%M}\n\n[시스템 프롬프트]\n{SYSTEM_PROMPT}\n\n"
        f"[사용자 프롬프트 형식]\n다음 리뷰들을 라벨링하세요.\n"
        f'[{{"id": 1, "book": "책 제목", "review": "리뷰 본문"}}, ...]\n',
        encoding="utf-8",
    )


def merge_and_report(sheet):
    ai = pd.read_csv(AI_CSV, encoding="utf-8-sig").drop_duplicates("label_id", keep="last")
    merged = sheet.drop(columns=["ai_label"], errors="ignore").merge(ai, on="label_id", how="left")
    cols = ["label_id", "review_id", "book_title", "review_text", "ai_label", "ai_confidence", "ai_reason",
            "label", "memo"]
    merged[cols].to_csv(MERGED_CSV, index=False, encoding="utf-8-sig")
    done = merged["ai_label"].notna().sum()
    print(f"\n=== AI 1차 라벨링 결과: {done:,} / {len(merged):,}건 ===")
    for label in LABELS:
        n = (merged["ai_label"] == label).sum()
        print(f"  {label:<5} {n:>5,}건 ({n / max(done, 1):.1%})")
    low = (merged["ai_confidence"] == "낮음").sum()
    print(f"  확신도 낮음: {low:,}건 ({low / max(done, 1):.1%})")
    print(f"저장: {MERGED_CSV}")


class QuotaExhausted(Exception):
    pass


QUOTA_HITS = {"count": 0}


def request_batch(client, config, batch, tries):
    """한 묶음을 보내고 결과를 받는다. 형식 오류는 tries번까지 재시도, 실패하면 None."""
    ids = [int(i) for i in batch["label_id"]]
    for attempt in range(1, tries + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME, contents=build_prompt(batch), config=config)
            rows = parse_response(response.text, ids)
            QUOTA_HITS["count"] = 0
            return rows
        except Exception as exc:  # 네트워크, 한도, 응답 형식 오류
            if is_quota_error(exc):
                QUOTA_HITS["count"] += 1
                if QUOTA_HITS["count"] >= 3:
                    raise QuotaExhausted() from exc
                print(f"  한도 초과 → {QUOTA_WAIT}초 대기 후 재시도")
                time.sleep(QUOTA_WAIT)
            else:
                print(f"  묶음 {ids[0]}~({len(ids)}건) 시도 {attempt}/{tries} 실패: {str(exc)[:100]}")
                time.sleep(3 * attempt)
    return None


def label_with_split(client, config, batch):
    """20건 묶음이 계속 실패하면 5건씩, 그래도 실패하면 1건씩 나눠 보낸다.
    (온도 0이라 같은 묶음은 같은 오류를 반복하므로, 쪼개서 문제의 리뷰만 골라낸다)"""
    rows = request_batch(client, config, batch, MAX_RETRIES)
    if rows is not None:
        return rows, []
    print(f"  → 5건씩 나눠서 다시 시도")
    rows, failed = [], []
    for start in range(0, len(batch), 5):
        part = batch.iloc[start:start + 5]
        got = request_batch(client, config, part, 2)
        if got is not None:
            rows += got
            continue
        for i in range(len(part)):  # 5건도 실패하면 1건씩
            one = part.iloc[i:i + 1]
            got = request_batch(client, config, one, 2)
            if got is not None:
                rows += got
            else:
                failed.append(int(one["label_id"].iloc[0]))
    return rows, failed


# ── 3. 실행 ─────────────────────────────────────────────
def main():
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(".env 파일에서 GEMINI_API_KEY를 찾을 수 없습니다.")
    client = genai.Client(api_key=api_key)
    config = genai_types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0,
        response_mime_type="application/json",
    )
    save_prompt_record()

    sheet = pd.read_csv(SHEET_CSV, encoding="utf-8-sig")
    done_ids = set()
    if AI_CSV.exists():
        done_ids = set(pd.read_csv(AI_CSV, encoding="utf-8-sig")["label_id"])
    todo = sheet[~sheet["label_id"].isin(done_ids)]
    print(f"모델: {MODEL_NAME} | 전체 {len(sheet):,}건 | 이미 완료 {len(done_ids):,}건 | 남은 {len(todo):,}건")

    saved = len(done_ids)
    failed_all = []
    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo.iloc[start:start + BATCH_SIZE]
        try:
            rows, failed = label_with_split(client, config, batch)
        except QuotaExhausted:
            print("\n무료 한도에 걸렸습니다. 한도가 초기화된 뒤(보통 새벽 4~5시) 다시 실행하면 이어서 합니다.")
            break
        failed_all += failed
        if rows:
            first_write = not AI_CSV.exists()  # 이어 쓸 때 BOM이 중간에 끼지 않도록 첫 기록만 utf-8-sig
            pd.DataFrame(rows).to_csv(AI_CSV, mode="a", header=first_write, index=False,
                                      encoding="utf-8-sig" if first_write else "utf-8")
            saved += len(rows)
        if failed:
            print(f"  라벨을 받지 못한 리뷰: label_id {failed} (다시 실행하면 재시도)")
        print(f"진행: {saved:,} / {len(sheet):,}건 저장", flush=True)
        time.sleep(PAUSE_SECONDS)

    if failed_all:
        print(f"\n끝까지 라벨을 받지 못한 리뷰 {len(failed_all)}건: {failed_all}")
        print("다시 실행하면 이 리뷰만 재시도합니다. 계속 실패하면 검수 화면에서 직접 라벨을 붙이면 됩니다.")
    if AI_CSV.exists():
        merge_and_report(sheet)


if __name__ == "__main__":
    main()
