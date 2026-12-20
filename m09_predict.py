"""
[5만 건 분류] 학습한 모델(deberta-v3-percy)로 reviews_50k.csv 전체에 감성 라벨을 붙인다.

- 토크나이저와 최대 길이(256)는 학습 때와 같게 맞춘다.
- 빠르게 돌리기 위해 길이가 비슷한 리뷰끼리 묶어서 예측한다. (결과는 원래 순서로 되돌림)

실행: python m09_predict.py  (m08_train_deberta.py로 학습을 마친 뒤)
결과: results/reviews_50k_pred.csv (원본 열 + pred_label, pred_id, 라벨별 확률)
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import DebertaV2ForSequenceClassification, DebertaV2Tokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "deberta-v3-percy"
IN_CSV = BASE_DIR / "data" / "processed" / "reviews_50k.csv"
OUT_CSV = BASE_DIR / "results" / "reviews_50k_pred.csv"
MAX_LENGTH = 256          # 학습 코드와 같은 값
BATCH_SIZE = 64
ID_TO_LABEL = {0: "부정", 1: "긍정", 2: "중립", 3: "관계없음"}


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("사용하는 장치:", device)

    tokenizer = DebertaV2Tokenizer.from_pretrained("microsoft/deberta-v3-base")
    model = DebertaV2ForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(device).eval()

    df = pd.read_csv(IN_CSV, encoding="utf-8-sig")
    texts = df["review_text"].astype(str).tolist()
    order = np.argsort([len(t) for t in texts])          # 길이순으로 묶어 패딩 낭비를 줄임
    probs = np.zeros((len(texts), 4), dtype=np.float32)

    start = time.time()
    for i in range(0, len(order), BATCH_SIZE):
        idx = order[i:i + BATCH_SIZE]
        enc = tokenizer([texts[j] for j in idx], truncation=True, max_length=MAX_LENGTH,
                        padding=True, return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        probs[idx] = torch.softmax(logits.float(), dim=1).cpu().numpy()
        done = min(i + BATCH_SIZE, len(order))
        if (i // BATCH_SIZE) % 50 == 0 or done == len(order):
            print(f"  {done:,} / {len(order):,}건 ({time.time() - start:.0f}초)", flush=True)

    df["pred_id"] = probs.argmax(axis=1)
    df["pred_label"] = df["pred_id"].map(ID_TO_LABEL)
    for k, name in ID_TO_LABEL.items():
        df[f"prob_{name}"] = probs[:, k].round(4)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("\n예측 라벨 분포:")
    print(df["pred_label"].value_counts().to_string())
    print(f"\n저장: {OUT_CSV.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
