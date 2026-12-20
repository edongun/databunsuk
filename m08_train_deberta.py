# =====================================================================
# 수업 KOELECTRA-Finetune.py를 그대로 사용하고, 영어 데이터에 맞춰 아래 6곳만 바꿈 ([변경 n] 표시)
#   1. 토크나이저·모델 클래스: Electra → DebertaV2 (DeBERTa V3는 V2 클래스를 사용)
#   2. 학습 데이터 경로: ratings_train2.txt → data/labeling/labeled_all.txt
#   3. 토크나이저: koelectra-base-v3-discriminator → microsoft/deberta-v3-base
#   4. 모델: koelectra-base-v3-discriminator → microsoft/deberta-v3-base
#   5. 라벨 수: 2 → 4 (0 부정, 1 긍정, 2 중립, 3 관계없음)
#   6. 저장 경로: koelectra-base-movie → deberta-v3-percy
# 학습 과정(토큰화, 8:2 분리, 학습 루프, 정확도 계산)은 수업 코드 그대로이며,
# 맨 끝에 epoch별 그래프와 검증 데이터 평가표를 그리는 코드만 덧붙임 ([추가] 표시)
# =====================================================================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import DebertaV2Tokenizer, DebertaV2ForSequenceClassification  # [변경 1] 영어 데이터 → DeBERTa V3
from transformers import get_linear_schedule_with_warmup, logging
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm

# 0. 디바이스 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("사용하는 장치: ", device)

# 1. 경고 메세지 제거
logging.set_verbosity_error()

# 2. 데이터 로드
train_data_path = "data/labeling/labeled_all.txt"  # [변경 2] 퍼시 잭슨 리뷰 라벨링 데이터
dataset = pd.read_csv(train_data_path, sep='\t').dropna(axis=0)
text = list(dataset['document'].values)
label = dataset['label'].values

num_to_print = 3
print("=== 데이터 확인 ===")
for j in range(num_to_print):
    print(f"영화 리뷰: {text[j][:20]}, \t긍부정 라벨 : {label[j]}")
print(f"\t * 학습 데이터의 수: {len(text)}")
print(f"\t * 부정 리뷰 수: {list(label).count(0)}")
print(f"\t * 긍정 리뷰 수: {list(label).count(1)}")

# 3. 텍스트 토큰화
tokenizer = DebertaV2Tokenizer.from_pretrained("microsoft/deberta-v3-base")  # [변경 3]
inputs = tokenizer(text, truncation=True, max_length=256, add_special_tokens=True,
                   padding="max_length")
input_ids = inputs['input_ids']
attention_mask = inputs['attention_mask']
print("\n=== 토큰화 결과 ===")
for j in range(num_to_print):
    print(f"{j+1}번째 데이터")
    print("== 토큰 ==")
    print(input_ids[j])
    print("== 어텐션 마스크 ==")
    print(attention_mask[j])

# 4. 데이터 분리
train, valid, train_y, valid_y = train_test_split(input_ids, label, test_size=0.2,
                                                  random_state=2026)
train_masks, valid_masks, _, _ = train_test_split(attention_mask, label, test_size=0.2,
                                                  random_state=2026)

# 5. pytorch의 데이터 설정
batch_size = 32
train_inputs = torch.tensor(train)
train_labels = torch.tensor(train_y)
train_masks = torch.tensor(train_masks)
train_data = TensorDataset(train_inputs, train_labels, train_masks)
train_sampler = RandomSampler(train_data)
train_dataloader = DataLoader(train_data, sampler=train_sampler, batch_size=batch_size)

valid_inputs = torch.tensor(valid)
valid_labels = torch.tensor(valid_y)
valid_masks = torch.tensor(valid_masks)
valid_data = TensorDataset(valid_inputs, valid_labels, valid_masks)
valid_sampler = SequentialSampler(valid_data)
valid_dataloader = DataLoader(valid_data, sampler=valid_sampler, batch_size=batch_size)

# 6. 모델 설정
model = DebertaV2ForSequenceClassification.from_pretrained('microsoft/deberta-v3-base',  # [변경 4]
                                                         num_labels=4)  # [변경 5] 부정/긍정/중립/관계없음
model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-04, eps=1e-06, betas=(0.9, 0.999))

epoch = 4
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0,
                                            num_training_steps=len(train_dataloader) * epoch)

epoch_results = []

# 7. 학습 진행 (중간에 학습 데이터와 검증 데이터의 정확도를 계산)
for e in range(0, epoch):
    # ==== 학습 시작 ====
    model.train()
    total_train_loss = 0

    progress_bar = tqdm(train_dataloader, desc=f"Training Epoch {e+1}", leave=False)

    for batch in progress_bar:
        batch_ids, batch_label, batch_mask = tuple(t.to(device) for t in batch)
        model.zero_grad()

        outputs = model(batch_ids, attention_mask=batch_mask, labels=batch_label)
        loss = outputs.loss
        total_train_loss += loss.item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        progress_bar.set_postfix({"loss": loss.item()})

    avg_train_loss = total_train_loss / len(train_dataloader)
    # ==== 학습 종료

    # ==== 학습 데이터에 대한 정화도 측정
    model.eval()
    progress_bar = tqdm(train_dataloader, desc=f"Evaluation Train Epoch {e+1}", leave=False)
    train_preds = []; train_true=[]
    for batch in progress_bar:
        batch_ids, batch_label, batch_mask = tuple(t.to(device) for t in batch)
        with torch.no_grad():
            outputs = model(batch_ids, attention_mask=batch_mask)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=1)
        train_preds.extend(preds.cpu().numpy())
        train_true.extend(batch_label.cpu().numpy())
    train_accuracy = np.sum(np.array(train_preds) == np.array(train_true)) / len(train_preds)
    # === 학습 데이터에 대한 정확도 측정 완료

    # === 검증데이터에 대한 정확도 측정
    progress_bar = tqdm(valid_dataloader, desc=f"Evaluation Train Epoch {e + 1}", leave=False)
    valid_preds = [];
    valid_true = []
    for batch in progress_bar:
        batch_ids, batch_label, batch_mask = tuple(t.to(device) for t in batch)
        with torch.no_grad():
            outputs = model(batch_ids, attention_mask=batch_mask)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=1)
        valid_preds.extend(preds.cpu().numpy())
        valid_true.extend(batch_label.cpu().numpy())
    valid_accuracy = np.sum(np.array(valid_preds) == np.array(valid_true)) / len(valid_preds)
    # === 검증데이터에 대한 정확도 측정 완료
    epoch_results.append((avg_train_loss, train_accuracy, valid_accuracy))

print("\n ===== 학습 경과 요약 =====")
for j , (loss, t_acc, v_acc) in enumerate(epoch_results, start=1):
    print(f"Epoch : {j}, Train loss: {loss:.4f}, Train ACC, {t_acc:.4f}, Valid ACC, {v_acc:.4f}")

print("\n ===== 모델 저장 =====")
save_path = "deberta-v3-percy"  # [변경 6]
model.cpu()
for param in model.parameters():
    if not param.is_contiguous():
        param.data = param.data.contiguous()
model.save_pretrained(save_path, '.pt')
print("\n ===== 종료 =====")

# ===== [추가] epoch별 loss·정확도 그래프와 검증 데이터 평가 (수업 코드 뒤에 덧붙임) =====
import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
epochs_x = list(range(1, len(epoch_results) + 1))
losses = [r[0] for r in epoch_results]
t_accs = [r[1] for r in epoch_results]
v_accs = [r[2] for r in epoch_results]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(epochs_x, losses, marker="o", color="#6a4ce2", linewidth=2)
ax1.set_title("Train loss by epoch"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
ax2.plot(epochs_x, t_accs, marker="o", color="#6a4ce2", linewidth=2, label="Train")
ax2.plot(epochs_x, v_accs, marker="s", color="#00b894", linewidth=2, label="Valid")
ax2.set_title("Accuracy by epoch"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_ylim(0, 1)
ax2.legend(frameon=False)
for ax in (ax1, ax2):
    ax.set_xticks(epochs_x); ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/fig6_training_curve.png", dpi=200)

names = ["negative", "positive", "neutral", "irrelevant"]
report = classification_report(valid_true, valid_preds, labels=[0, 1, 2, 3], target_names=names, digits=3, zero_division=0)
cm = confusion_matrix(valid_true, valid_preds, labels=[0, 1, 2, 3])
print("\n ===== 검증 데이터 평가 (마지막 epoch) =====")
print(report)
print("혼동행렬 (행: 정답, 열: 예측 / 순서: 부정, 긍정, 중립, 관계없음)")
print(cm)
with open("results/training_result.json", "w", encoding="utf-8") as f:
    json.dump({"epochs": [{"epoch": i, "train_loss": l, "train_acc": t, "valid_acc": v}
                          for i, l, t, v in zip(epochs_x, losses, t_accs, v_accs)],
               "lr": optimizer.defaults["lr"], "batch_size": batch_size,
               "valid_report": report, "valid_confusion": cm.tolist(),
               "valid_majority_share": float(np.bincount(np.array(valid_true), minlength=4).max() / len(valid_true))},
              f, ensure_ascii=False, indent=2)
