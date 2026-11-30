"""Click-only rating page for the 30 experiment-3 results.

Run:  streamlit run scripts/rate_exp3.py
      streamlit run scripts/rate_exp3.py -- --rater 吳則顯

Reads data/exp3/rating_sheet.csv and saves every click to
data/exp3/rating_<rater>.csv (same columns, scores filled in). Runs only on
this computer; nothing is uploaded.
"""
import argparse
import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "data" / "exp3" / "rating_sheet.csv"
SCORE, SUPPORT = "說明合理(1-5)", "來源有支持結論(Y/N)"
VERDICT_ZH = {"false": "不實", "misleading": "誤導", "true": "正確", "unverifiable": "無法查證"}

ap = argparse.ArgumentParser()
ap.add_argument("--rater", default="江柏賢")
rater = ap.parse_args(sys.argv[1:]).rater
OUT = ROOT / "data" / "exp3" / f"rating_{rater}.csv"

st.set_page_config(page_title=f"實驗三評分：{rater}", layout="centered")


@st.cache_data
def load_sheet() -> pd.DataFrame:
    return pd.read_csv(SHEET, encoding="utf-8-sig", dtype=str).fillna("")


def is_done(r) -> bool:
    return bool(r[SCORE]) and bool(r[SUPPORT])


if "df" not in st.session_state:
    df = load_sheet()
    if OUT.exists():  # resume
        done = pd.read_csv(OUT, encoding="utf-8-sig", dtype=str).fillna("").set_index("row_id")
        for col in (SCORE, SUPPORT):
            df[col] = df.row_id.map(done[col]).fillna("")
    # Hybrid often returns word-for-word the same result as db_only or web_only.
    # Identical results are rated once; the score is copied to the twin.
    df["_sig"] = df.id + "\x00" + df["結論"] + "\x00" + df["說法與說明"] + "\x00" + df["來源"]
    for _, g in df.groupby("_sig"):
        for col in (SCORE, SUPPORT):
            vals = [v for v in g[col] if v]
            if vals:
                df.loc[g.index, col] = vals[0]
    # No sources -> "sources support the verdict" can only be No.
    df.loc[df["來源"].str.strip() == "", SUPPORT] = "N"
    st.session_state.df = df
    st.session_state.shown = [int(g.index[0]) for _, g in df.groupby("_sig", sort=False)]
    st.session_state.shown.sort()
    todo = [k for k in st.session_state.shown if not is_done(df.loc[k])]
    st.session_state.pos = st.session_state.shown.index(todo[0]) if todo else 0
df = st.session_state.df
shown = st.session_state.shown


def save():
    df.drop(columns="_sig").to_csv(OUT, index=False, encoding="utf-8-sig")


def set_value(col, value):
    i = shown[st.session_state.pos]
    df.loc[df["_sig"] == df.at[i, "_sig"], col] = value  # the row and its identical twin
    save()
    if is_done(df.loc[i]):  # both answered -> next unfinished row
        later = [p for p in range(st.session_state.pos + 1, len(shown)) if not is_done(df.loc[shown[p]])]
        if later:
            st.session_state.pos = later[0]


n_done = sum(is_done(df.loc[k]) for k in shown)
left = len(shown) - n_done
st.progress(n_done / len(shown), text=f"{rater}：還剩 {left} 筆（重複的結果只評一次，自動套用）")

pos = st.session_state.pos
i = shown[pos]
row = df.loc[i]
nav = st.columns([1, 3, 1])
if nav[0].button("← 上一筆", disabled=pos == 0, use_container_width=True):
    st.session_state.pos -= 1
    st.rerun()
nav[1].markdown(f"<div style='text-align:center;font-size:1.2rem'><b>第 {pos + 1} / {len(shown)} 筆</b>"
                f"{'　✅' if is_done(row) else ''}</div>", unsafe_allow_html=True)
if nav[2].button("下一筆 →", disabled=pos == len(shown) - 1, use_container_width=True):
    st.session_state.pos += 1
    st.rerun()

with st.expander("訊息", expanded=True):
    st.markdown(f"<div style='white-space:pre-wrap;line-height:1.7'>{html.escape(row['訊息'])}</div>",
                unsafe_allow_html=True)

st.markdown(f"#### 結論：{VERDICT_ZH.get(row['結論'], row['結論'])}")
for line in row["說法與說明"].splitlines():
    for en, zh in VERDICT_ZH.items():
        line = line.replace(f"[{en}]", f"【{zh}】", 1)
    st.markdown(f"- {html.escape(line)}")
st.markdown("**來源**")
if row["來源"].strip():
    for line in row["來源"].splitlines():
        st.markdown(f"- {html.escape(line)}")  # links shown as text, not clickable
else:
    st.caption("沒有來源")

st.divider()
st.markdown("**說明合理嗎？** 1＝完全不合理，5＝非常合理")
cols = st.columns(5)
for k in range(1, 6):
    picked = row[SCORE] == str(k)
    if cols[k - 1].button(str(k), key=f"s{i}_{k}", type="primary" if picked else "secondary",
                          use_container_width=True):
        set_value(SCORE, str(k))
        st.rerun()

if not row["來源"].strip():
    st.caption("沒有來源，「來源有支持結論」自動記為「否」。")
else:
    st.markdown("**來源有支持結論嗎？**")
    cols = st.columns(2)
    for k, label in (("Y", "是"), ("N", "否")):
        picked = row[SUPPORT] == k
        if cols[0 if k == "Y" else 1].button(label, key=f"y{i}_{k}", type="primary" if picked else "secondary",
                                             use_container_width=True):
            set_value(SUPPORT, k)
            st.rerun()

if left == 0:
    st.success(f"全部完成！已存到 {OUT.relative_to(ROOT)}")
