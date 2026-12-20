"""
[EDA와 결과 분석] 보고서·포스터에 쓸 그림과 숫자를 한 번에 만든다.

그림 (figures/, 그림 속 글자는 한글 폰트 문제를 피하려고 영어로 표기)
  fig1  원본: 책별 수집 리뷰 수 (출간 전 / 출간 후)
  fig2  원본: 책별 팬 활동 (출간 전 기대 리뷰 수 vs 출간 후 30일 리뷰 수)
  fig3  원본: 별점 분포
  fig4  학습 데이터: 라벨 분포
  fig5  학습 데이터: 별점별 라벨 비율 (별점과 본문 감성이 얼마나 다른지)
  fig6  모델 학습 곡선 (m08_train_deberta.py가 만듦)
  fig7  결과: 책별 감성 비율 (5만 건 예측)
  fig8  결과: 출간 후 30일 이내 감성 비율 (같은 기간으로 맞춘 비교)
  fig9  결과: 출간 후 경과 기간별 감성 비율
  fig10 결과: 시리즈별 책장 태그 비율 (재독, 오디오북 등)
숫자 (results/)
  analysis_summary.txt  보고서에 옮길 핵심 숫자
  lda_topics.txt        시리즈 × 감성별 LDA 토픽 키워드

실행: python m10_analysis.py   (m09_predict.py 다음)
"""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "data" / "raw" / "all_books.csv"
PRE_CSV = BASE_DIR / "data" / "processed" / "pre_release_reviews.csv"
PRED_CSV = BASE_DIR / "results" / "reviews_50k_pred.csv"
MERGED_CSV = BASE_DIR / "data" / "labeling" / "labeling_merged.csv"
INFO_CSV = BASE_DIR / "data" / "labeling" / "sample_info.csv"
TRAIN_JSON = BASE_DIR / "results" / "training_result.json"
FIG_DIR = BASE_DIR / "figures"
RES_DIR = BASE_DIR / "results"

# 17권: (제목, 짧은 이름, 시리즈 그룹, 출간일)
BOOKS = [
    ("The Lightning Thief", "PJO1 Lightning Thief", "PJO 1-5", "2005-06-28"),
    ("The Sea of Monsters", "PJO2 Sea of Monsters", "PJO 1-5", "2006-04-01"),
    ("The Titan's Curse", "PJO3 Titan's Curse", "PJO 1-5", "2007-05-01"),
    ("The Battle of the Labyrinth", "PJO4 Battle of the Labyrinth", "PJO 1-5", "2008-05-06"),
    ("The Last Olympian", "PJO5 Last Olympian", "PJO 1-5", "2009-05-05"),
    ("The Lost Hero", "HOO1 Lost Hero", "Heroes of Olympus", "2010-10-12"),
    ("The Son of Neptune", "HOO2 Son of Neptune", "Heroes of Olympus", "2011-10-04"),
    ("The Mark of Athena", "HOO3 Mark of Athena", "Heroes of Olympus", "2012-10-02"),
    ("The House of Hades", "HOO4 House of Hades", "Heroes of Olympus", "2013-10-08"),
    ("The Blood of Olympus", "HOO5 Blood of Olympus", "Heroes of Olympus", "2014-10-07"),
    ("The Hidden Oracle", "TOA1 Hidden Oracle", "Trials of Apollo", "2016-05-03"),
    ("The Dark Prophecy", "TOA2 Dark Prophecy", "Trials of Apollo", "2017-05-02"),
    ("The Burning Maze", "TOA3 Burning Maze", "Trials of Apollo", "2018-05-01"),
    ("The Tyrant's Tomb", "TOA4 Tyrant's Tomb", "Trials of Apollo", "2019-09-24"),
    ("The Tower of Nero", "TOA5 Tower of Nero", "Trials of Apollo", "2020-10-06"),
    ("The Chalice of the Gods", "PJO6 Chalice of the Gods", "PJO 6-7 (return)", "2023-09-26"),
    ("Wrath of the Triple Goddess", "PJO7 Wrath of the Triple Goddess", "PJO 6-7 (return)", "2024-09-24"),
]
TITLES = [b[0] for b in BOOKS]
SHORT = {b[0]: b[1] for b in BOOKS}
GROUP = {b[0]: b[2] for b in BOOKS}
PUB = {b[0]: b[3] for b in BOOKS}
GROUPS = ["PJO 1-5", "Heroes of Olympus", "Trials of Apollo", "PJO 6-7 (return)"]
# 출간 직후 반응을 비교할 수 있는 책: 4~17권
# (Goodreads는 2007년 1월 개설. 1~2권은 개설 전 출간, 3권은 개설 4개월 뒤라 출간 후 30일 리뷰가 2건뿐)
LATER = TITLES[3:]

# 색: 감성(파랑-빨강 + 회색), 시리즈(검증한 3색 + 같은 계열의 옅은 보라)
SENT_ORDER = ["긍정", "중립", "관계없음", "부정"]
SENT_EN = {"긍정": "Positive", "중립": "Neutral", "관계없음": "Irrelevant", "부정": "Negative"}
SENT_COLOR = {"긍정": "#257de0", "중립": "#a6a6a6", "관계없음": "#d9d9d9", "부정": "#ec4647"}
GROUP_COLOR = {"PJO 1-5": "#6a4ce2", "Heroes of Olympus": "#00b894",
               "Trials of Apollo": "#f2a600", "PJO 6-7 (return)": "#b3a6f0"}
TEXT, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": TEXT, "axes.titleweight": "bold", "axes.titlesize": 12, "figure.dpi": 100,
})

summary = []


def say(text=""):
    print(text)
    summary.append(text)


def clean_axes(ax, grid_axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, alpha=0.25)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"  그림 저장: figures/{name}")


def stacked_share(ax, table, order, colors, labels_en, min_label=0.08):
    """100% 가로 누적 막대. table: 행=항목, 열=범주(비율)."""
    left = np.zeros(len(table))
    y = np.arange(len(table))
    for cat in order:
        vals = table[cat].values if cat in table else np.zeros(len(table))
        ax.barh(y, vals, left=left, color=colors[cat], edgecolor="white", linewidth=1.2,
                label=labels_en[cat], height=0.72)
        for yi, (l, v) in enumerate(zip(left, vals)):
            if v >= min_label:
                ink = "white" if cat in ("긍정", "부정") else TEXT
                ax.text(l + v / 2, yi, f"{v:.0%}", ha="center", va="center", fontsize=8, color=ink)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(table.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.spines[["top", "right"]].set_visible(False)


# ── 1. 원본 데이터 EDA ───────────────────────────────────
def raw_eda():
    say("=== 1. 원본 데이터 EDA ===")
    raw = pd.read_csv(RAW_CSV, encoding="utf-8-sig", dtype={"review_date": str})
    raw["pub_date"] = raw["book_title"].map(PUB)
    raw["pre"] = raw["review_date"] < raw["pub_date"]
    raw["days"] = (pd.to_datetime(raw["review_date"]) - pd.to_datetime(raw["pub_date"])).dt.days
    say(f"원본 {len(raw):,}건 / 출간 전 {raw['pre'].sum():,}건 / 출간 후 {(~raw['pre']).sum():,}건")

    counts = raw.groupby("book_title")["pre"].agg(pre="sum", total="size").reindex(TITLES)
    counts["post"] = counts["total"] - counts["pre"]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    y = np.arange(len(TITLES))
    ax.barh(y, counts["post"], color="#6a4ce2", height=0.72, label="After release")
    ax.barh(y, counts["pre"], left=counts["post"], color="#f2a600", height=0.72,
            edgecolor="white", linewidth=1.2, label="Before release (anticipation)")
    for yi, (p, q) in enumerate(zip(counts["post"], counts["pre"])):
        ax.text(p + q + 60, yi, f"{p + q:,}", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(y); ax.set_yticklabels([SHORT[t] for t in TITLES]); ax.invert_yaxis()
    ax.set_xlabel("Collected reviews"); ax.set_title("Collected Goodreads reviews per book (oldest first)")
    ax.legend(frameon=False, loc="lower right"); clean_axes(ax)
    save(fig, "fig1_raw_reviews_per_book.png")

    # 팬 활동: 출간 전 리뷰 수 vs 출간 후 30일 리뷰 수 (1~3권은 Goodreads 개설 전 출간이라 제외)
    later = LATER
    pre_n = raw[raw["pre"]].groupby("book_title").size().reindex(later).fillna(0)
    d30 = raw[(~raw["pre"]) & (raw["days"] < 30)].groupby("book_title").size().reindex(later).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(later))
    ax.barh(y - 0.19, pre_n, height=0.36, color="#f2a600", label="Reviews before release")
    ax.barh(y + 0.19, d30, height=0.36, color="#6a4ce2", label="Reviews in first 30 days")
    for yi, (a, b) in enumerate(zip(pre_n, d30)):
        ax.text(a + 40, yi - 0.19, f"{int(a):,}", va="center", fontsize=7.5, color=MUTED)
        ax.text(b + 40, yi + 0.19, f"{int(b):,}", va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(y); ax.set_yticklabels([SHORT[t] for t in later]); ax.invert_yaxis()
    ax.set_xlabel("Reviews"); ax.set_title("Fan activity around each release (books 4-17)")
    ax.legend(frameon=False, loc="lower right"); clean_axes(ax)
    save(fig, "fig2_raw_fan_activity.png")
    say("책별 출간 전 리뷰 수 / 출간 후 30일 리뷰 수 (전체 언어):")
    for t in later:
        say(f"  {SHORT[t]:<34} 출간 전 {int(pre_n[t]):>5,} | 30일 {int(d30[t]):>5,}")
    say("  ※ 수집이 책당 '출간 후 영어 3,500건'에서 멈추므로, 30일 안에 3,500건을 넘긴 책은 30일 값이 최소치임")

    post = raw[~raw["pre"]]
    star = post["star_rating"].fillna(0).astype(int).value_counts().reindex([1, 2, 3, 4, 5, 0]).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    names = ["1", "2", "3", "4", "5", "No rating"]
    ax.bar(names, star.values, color="#6a4ce2", width=0.65)
    for i, v in enumerate(star.values):
        ax.text(i, v + 200, f"{v / star.sum():.1%}", ha="center", fontsize=8, color=MUTED)
    ax.set_xlabel("Star rating"); ax.set_ylabel("Reviews")
    ax.set_title("Star ratings of post-release reviews"); clean_axes(ax, "y")
    save(fig, "fig3_raw_star_distribution.png")
    say("출간 후 리뷰 별점 분포: " + ", ".join(f"{n} {v / star.sum():.1%}" for n, v in zip(names, star.values)))
    say("")


# ── 2. 학습 데이터 EDA ───────────────────────────────────
def label_eda():
    say("=== 2. 학습 데이터 EDA ===")
    lab = pd.read_csv(MERGED_CSV, encoding="utf-8-sig")
    info = pd.read_csv(INFO_CSV, encoding="utf-8-sig")[["label_id", "star_rating"]]
    lab = lab.merge(info, on="label_id", how="left")
    src = lab["label_source"].value_counts()
    say(f"라벨 {len(lab):,}건 (본인 검수 {src.get('human', 0):,}건, AI 1차 라벨 {src.get('ai', 0):,}건)")

    cnt = lab["label"].value_counts().reindex(SENT_ORDER).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = [SENT_EN[s] for s in SENT_ORDER]
    ax.bar(x, cnt.values, color=[SENT_COLOR[s] for s in SENT_ORDER], width=0.6)
    for i, v in enumerate(cnt.values):
        ax.text(i, v + 15, f"{int(v):,} ({v / cnt.sum():.1%})", ha="center", fontsize=8.5, color=TEXT)
    ax.set_ylabel("Reviews"); ax.set_title(f"Label distribution of the training data (n={len(lab):,})")
    clean_axes(ax, "y")
    save(fig, "fig4_label_distribution.png")
    say("라벨 분포: " + ", ".join(f"{s} {int(cnt[s]):,} ({cnt[s] / cnt.sum():.1%})" for s in SENT_ORDER))
    say("  ※ 라벨링 표본은 낮은 별점을 일부러 많이 뽑았으므로 이 비율은 실제 독자 반응 비율이 아님")

    lab["star"] = lab["star_rating"].fillna(0).astype(int)
    tab = pd.crosstab(lab["star"], lab["label"], normalize="index").reindex(columns=SENT_ORDER).fillna(0)
    tab = tab.reindex([1, 2, 3, 4, 5, 0]).dropna(how="all")
    tab.index = [f"{i} star" if i else "No rating" for i in tab.index]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    stacked_share(ax, tab, SENT_ORDER, SENT_COLOR, SENT_EN)
    ax.set_title("Text sentiment label by star rating (training data)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "fig5_label_by_star.png")
    three = tab.loc["3 star"] if "3 star" in tab.index else None
    if three is not None:
        say("3점 리뷰의 본문 라벨: " + ", ".join(f"{s} {three[s]:.1%}" for s in SENT_ORDER)
            + "  → 별점만으로는 본문 감성을 알 수 없음")
    say("")


# ── 3. 모델 학습 결과 ────────────────────────────────────
def training_summary():
    if not TRAIN_JSON.exists():
        return
    say("=== 3. 모델 학습 결과 ===")
    tr = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))
    say(f"학습률 {tr['lr']}, 배치 {tr['batch_size']}")
    for e in tr["epochs"]:
        say(f"  Epoch {e['epoch']}: train loss {e['train_loss']:.4f}, train acc {e['train_acc']:.4f}, "
            f"valid acc {e['valid_acc']:.4f}")
    say(f"검증 데이터 최빈 라벨 비율(찍기 기준선): {tr['valid_majority_share']:.4f}")
    say(tr["valid_report"])
    say("")


# ── 4. 5만 건 예측 결과 분석 ─────────────────────────────
def result_analysis():
    say("=== 4. 5만 건 예측 결과 ===")
    df = pd.read_csv(PRED_CSV, encoding="utf-8-sig", dtype={"review_date": str})
    df["days"] = (pd.to_datetime(df["review_date"]) - pd.to_datetime(df["pub_date"])).dt.days
    df["group"] = df["book_title"].map(GROUP)
    say("전체 예측 분포: " + ", ".join(f"{s} {v:.1%}" for s, v in
                                   df["pred_label"].value_counts(normalize=True).reindex(SENT_ORDER).items()))

    # 책별 감성 비율
    tab = pd.crosstab(df["book_title"], df["pred_label"], normalize="index").reindex(TITLES).reindex(
        columns=SENT_ORDER).fillna(0)
    tab.index = [SHORT[t] for t in TITLES]
    fig, ax = plt.subplots(figsize=(10, 7))
    stacked_share(ax, tab, SENT_ORDER, SENT_COLOR, SENT_EN)
    ax.set_title("Predicted sentiment of the earliest ~2,940 post-release reviews per book")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    save(fig, "fig7_sentiment_by_book.png")
    say("책별 예측 비율 (긍정 / 부정 / 중립 / 관계없음):")
    for t in TITLES:
        r = tab.loc[SHORT[t]]
        say(f"  {SHORT[t]:<34} {r['긍정']:.1%} / {r['부정']:.1%} / {r['중립']:.1%} / {r['관계없음']:.1%}")

    grp = pd.crosstab(df["group"], df["pred_label"], normalize="index").reindex(GROUPS).reindex(
        columns=SENT_ORDER).fillna(0)
    say("시리즈별 예측 비율 (긍정 / 부정):")
    for g in GROUPS:
        say(f"  {g:<20} {grp.loc[g, '긍정']:.1%} / {grp.loc[g, '부정']:.1%}")

    # 같은 기간(출간 후 30일)으로 맞춘 비교: 1~3권은 해당 기간 리뷰가 없거나 거의 없어 제외
    later = LATER
    w = df[(df["book_title"].isin(later)) & (df["days"] < 30)]
    t30 = pd.crosstab(w["book_title"], w["pred_label"], normalize="index").reindex(later).reindex(
        columns=SENT_ORDER).fillna(0)
    n30 = w.groupby("book_title").size().reindex(later)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(later))
    for s in ["긍정", "부정"]:
        ax.plot(x, t30[s].values, marker="o", markersize=7, linewidth=2, color=SENT_COLOR[s], label=SENT_EN[s])
        for xi, v in zip(x, t30[s].values):
            ax.text(xi, v + (0.025 if s == "긍정" else -0.05), f"{v:.0%}", ha="center", fontsize=7.5, color=MUTED)
    prev = None
    for xi, t in enumerate(later):          # 시리즈 경계선
        if prev and GROUP[t] != GROUP[prev]:
            ax.axvline(xi - 0.5, color="#cccccc", linewidth=1, linestyle="--")
        prev = t
    ax.set_xticks(x); ax.set_xticklabels([SHORT[t].split(" ")[0] for t in later])
    ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Share of reviews"); ax.set_title("Sentiment in the first 30 days after release (books 4-17)")
    ax.legend(frameon=False, loc="center right"); clean_axes(ax, "y")
    save(fig, "fig8_sentiment_first_30_days.png")
    say("출간 후 30일 이내 예측 비율 (긍정 / 부정, 리뷰 수):")
    for t in later:
        say(f"  {SHORT[t]:<34} {t30.loc[t, '긍정']:.1%} / {t30.loc[t, '부정']:.1%} (n={int(n30[t]):,})")

    # 출간 후 경과 기간별 감성 (4~17권)
    bins = [-1, 7, 30, 90, 365, 100000]
    names = ["Week 1", "Day 8-30", "Day 31-90", "Day 91-365", "After 1 year"]
    v = df[df["book_title"].isin(later)].copy()
    v["period"] = pd.cut(v["days"], bins=bins, labels=names)
    tp = pd.crosstab(v["period"], v["pred_label"], normalize="index").reindex(columns=SENT_ORDER).fillna(0)
    np_ = v.groupby("period", observed=False).size()
    tp.index = [f"{p} (n={np_[p]:,})" for p in tp.index]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    stacked_share(ax, tp, SENT_ORDER, SENT_COLOR, SENT_EN)
    ax.set_title("Sentiment by time since release (books 4-17)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "fig9_sentiment_by_time_since_release.png")
    say("출간 후 경과 기간별 (긍정 / 부정): " + "; ".join(
        f"{i} {r['긍정']:.1%} / {r['부정']:.1%}" for i, r in tp.iterrows()))

    # 별점과 예측 감성
    df["star"] = df["star_rating"].fillna(0).astype(int)
    m = df[df["star"] > 0].groupby("pred_label")["star"].mean().reindex(SENT_ORDER)
    say("예측 라벨별 평균 별점: " + ", ".join(f"{s} {m[s]:.2f}" for s in SENT_ORDER if not np.isnan(m[s])))

    # 책장 태그 (리뷰어가 수집 시점에 붙여둔 태그, 리뷰당 최대 3개 표시)
    tags = {"Re-read": r"re-?read", "Audiobook": r"audio", "Favorites": r"fav",
            "Kids / middle grade": r"child|kid|middle|juvenile|\bmg\b", "YA / teen": r"\bya\b|young|teen"}
    sh = df["shelves"].fillna("").str.lower()
    share = pd.DataFrame({k: sh.str.contains(p, regex=True) for k, p in tags.items()})
    share["group"] = df["group"]
    st = share.groupby("group")[list(tags)].mean().reindex(GROUPS)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(tags)); wbar = 0.2
    for i, g in enumerate(GROUPS):
        ax.bar(x + (i - 1.5) * wbar, st.loc[g].values, width=wbar * 0.92, color=GROUP_COLOR[g], label=g)
    ax.set_xticks(x); ax.set_xticklabels(list(tags))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Share of reviews with tag")
    ax.set_title("Reader shelf tags by series (shown tags at collection time, max 3 per review)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1)); clean_axes(ax, "y")
    save(fig, "fig10_shelf_tags_by_series.png")
    say("시리즈별 책장 태그 비율:")
    for g in GROUPS:
        say(f"  {g:<20} " + ", ".join(f"{k} {st.loc[g, k]:.1%}" for k in tags))
    say("")
    return df


# ── 5. LDA 토픽모델링 ────────────────────────────────────
NAMES = """percy annabeth grover jason piper leo hazel frank nico reyna apollo meg lester thalia luke
rachel tyson clarisse chiron kronos gaea gaia octavian will solace calypso festus coach hedge sally
paul poseidon zeus hades athena ares hermes dionysus artemis rick riordan jackson olympians olympus
heroes demigod demigods camp half blood jupiter nero caligula commodus python trials lightning thief
titan labyrinth olympian neptune athena hades oracle prophecy maze tyrant tomb tower chalice goddess
triple wrath sea monsters curse battle mark house lost hero son dark hidden burning""".split()
STOP = list(ENGLISH_STOP_WORDS.union(NAMES).union(
    "book books series read reading reader story just really like don didn did ve ll im it's i'm "
    "one also get got would could much many even still way well thing things know think".split()))


def lda(df):
    lines = ["=== LDA 토픽모델링 (시리즈 × 감성, 토픽 4개, 토픽별 상위 10단어) ===",
             "불용어: 영어 기본 불용어 + 인물·지명·책 제목 + 의미 없는 리뷰 상투어", ""]
    for g in GROUPS:
        for s in ["긍정", "부정"]:
            docs = df[(df["group"] == g) & (df["pred_label"] == s)]["review_text"].astype(str)
            if len(docs) < 50:
                lines.append(f"[{g} / {s}] 리뷰가 {len(docs)}건뿐이라 생략")
                continue
            vec = CountVectorizer(stop_words=STOP, min_df=5, max_df=0.5, token_pattern=r"(?u)\b[a-z][a-z]{2,}\b")
            X = vec.fit_transform(docs.str.lower())
            model = LatentDirichletAllocation(n_components=4, random_state=42, learning_method="batch", max_iter=20)
            model.fit(X)
            words = np.array(vec.get_feature_names_out())
            lines.append(f"[{g} / {s}] 리뷰 {len(docs):,}건")
            for k, comp in enumerate(model.components_):
                lines.append(f"  토픽{k + 1}: " + ", ".join(words[comp.argsort()[::-1][:10]]))
            lines.append("")
    (RES_DIR / "lda_topics.txt").write_text("\n".join(lines), encoding="utf-8")
    print("  저장: results/lda_topics.txt")


def main():
    FIG_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(exist_ok=True)
    raw_eda()
    label_eda()
    training_summary()
    df = result_analysis()
    lda(df)
    (RES_DIR / "analysis_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n저장: results/analysis_summary.txt")


if __name__ == "__main__":
    main()
