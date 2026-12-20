"""[부가정보 분석] 날짜·별점·책장 태그로 본 반응 변화와 시리즈별 LDA (fig5~fig7, results/star_summary.txt, results/lda_topics_high_star.txt)
실행: python m11_metadata_analysis.py"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import m10_analysis as m  # 책 목록·색상·불용어 공유
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

df = pd.read_csv("data/processed/reviews_50k.csv", encoding="utf-8-sig", dtype={"review_date": str})
df["days"] = (pd.to_datetime(df["review_date"]) - pd.to_datetime(df["pub_date"])).dt.days
df["group"] = df["book_title"].map(m.GROUP)
df["star"] = df["star_rating"]
r = df[df["star"].notna()]
out = []
# 책별 평균 별점, 고평가(4~5)·저평가(1~2) 비율: 출간 후 30일 (4~17권)
w = r[(r["book_title"].isin(m.LATER)) & (r["days"] < 30)]
g = w.groupby("book_title").agg(n=("star", "size"), mean=("star", "mean"),
                                high=("star", lambda s: (s >= 4).mean()), low=("star", lambda s: (s <= 2).mean())).reindex(m.LATER)
fig, ax = plt.subplots(figsize=(11, 4.6))
x = np.arange(len(m.LATER))
ax.plot(x, g["mean"], marker="o", markersize=7, linewidth=2, color="#6a4ce2")
for xi, v in zip(x, g["mean"]):
    ax.text(xi, v + 0.04, f"{v:.2f}", ha="center", fontsize=8, color=m.MUTED)
prev = None
for xi, t in enumerate(m.LATER):
    if prev and m.GROUP[t] != m.GROUP[prev]:
        ax.axvline(xi - 0.5, color="#cccccc", linewidth=1, linestyle="--")
    prev = t
ax.set_xticks(x); ax.set_xticklabels([m.SHORT[t].split(" ")[0] for t in m.LATER])
ax.set_ylim(3.5, 5); ax.set_ylabel("Mean star rating")
ax.set_title("Mean star rating in the first 30 days after release (books 4-17)"); m.clean_axes(ax, "y")
m.save(fig, "fig5_star_first_30_days.png")
out.append("출간 후 30일 평균 별점 / 4~5점 비율 / 1~2점 비율 (n):")
for t in m.LATER:
    out.append(f"  {m.SHORT[t]:<34} {g.loc[t,'mean']:.2f} / {g.loc[t,'high']:.1%} / {g.loc[t,'low']:.1%} (n={int(g.loc[t,'n']):,})")
# 경과 기간별 평균 별점
bins = [-1, 7, 30, 90, 365, 100000]; names = ["Week 1", "Day 8-30", "Day 31-90", "Day 91-365", "After 1 year"]
v = r[r["book_title"].isin(m.LATER)].copy(); v["period"] = pd.cut(v["days"], bins=bins, labels=names)
p = v.groupby("period", observed=False)["star"].agg(["mean", "size", lambda s: (s <= 2).mean()])
p.columns = ["mean", "n", "low"]
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(names, p["mean"], color="#6a4ce2", width=0.6)
for i, (mv, n) in enumerate(zip(p["mean"], p["n"])):
    ax.text(i, mv + 0.02, f"{mv:.2f}\n(n={n:,})", ha="center", fontsize=8, color=m.MUTED)
ax.set_ylim(3.5, 4.8); ax.set_ylabel("Mean star rating")
ax.set_title("Mean star rating by time since release (books 4-17)"); m.clean_axes(ax, "y")
m.save(fig, "fig6_star_by_time.png")
out.append("출간 후 경과 기간별 평균 별점 / 1~2점 비율: " + "; ".join(f"{i} {row['mean']:.2f} / {row['low']:.1%} (n={int(row['n']):,})" for i, row in p.iterrows()))
# 시리즈별 평균 별점
s = r.groupby("group")["star"].agg(["mean", "size"]).reindex(m.GROUPS)
out.append("시리즈별 평균 별점: " + "; ".join(f"{i} {row['mean']:.2f} (n={int(row['size']):,})" for i, row in s.iterrows()))
# 책장 태그
tags = {"Re-read": r"re-?read", "Audiobook": r"audio", "Favorites": r"fav",
        "Kids / middle grade": r"child|kid|middle|juvenile|\bmg\b", "YA / teen": r"\bya\b|young|teen"}
sh = df["shelves"].fillna("").str.lower()
share = pd.DataFrame({k: sh.str.contains(pt, regex=True) for k, pt in tags.items()}); share["group"] = df["group"]
st = share.groupby("group")[list(tags)].mean().reindex(m.GROUPS)
fig, ax = plt.subplots(figsize=(10, 4.4)); x = np.arange(len(tags)); wb = 0.2
for i, gname in enumerate(m.GROUPS):
    ax.bar(x + (i - 1.5) * wb, st.loc[gname].values, width=wb * 0.92, color=m.GROUP_COLOR[gname], label=gname)
ax.set_xticks(x); ax.set_xticklabels(list(tags))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_ylabel("Share of reviews with tag"); ax.set_title("Reader shelf tags by series")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1)); m.clean_axes(ax, "y")
m.save(fig, "fig7_shelf_tags_by_series.png")
out.append("시리즈별 책장 태그 비율:")
for gname in m.GROUPS:
    out.append(f"  {gname:<20} " + ", ".join(f"{k} {st.loc[gname, k]:.1%}" for k in tags))
# LDA: 시리즈별 고평가(4~5점) 리뷰
lines = []
for gname in m.GROUPS:
    docs = r[(r["group"] == gname) & (r["star"] >= 4)]["review_text"].astype(str).str.lower()
    vec = CountVectorizer(stop_words=m.STOP, min_df=5, max_df=0.5, token_pattern=r"(?u)\b[a-z][a-z]{2,}\b")
    X = vec.fit_transform(docs)
    lda = LatentDirichletAllocation(n_components=4, random_state=42, max_iter=15).fit(X)
    words = np.array(vec.get_feature_names_out())
    lines.append(f"[{gname} / 4~5점 리뷰 {len(docs):,}건]")
    for k, comp in enumerate(lda.components_):
        lines.append(f"  토픽{k+1}: " + ", ".join(words[comp.argsort()[::-1][:10]]))
open("results/lda_topics_high_star.txt", "w", encoding="utf-8").write("\n".join(lines))
open("results/star_summary.txt", "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out)); print(); print("\n".join(lines))
