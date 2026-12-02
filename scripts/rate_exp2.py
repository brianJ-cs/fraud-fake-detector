"""Click-only (or keyboard) rating page for experiment 2: the 50 scam-span cases.

Run:  streamlit run scripts/rate_exp2.py --server.headless true

Reads data/exp2/reviewer_2.csv (from 吳則顯) and saves every click to
data/exp2/reviewer_2_江柏賢.csv with the same columns. Runs only on this computer.

Keys:  1 / 2  = 已標片段都合理：是 / 否   (skipped for cases with no span shown)
       3 / 4  = 有漏標：是 / 否
"""
import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "data" / "exp2" / "reviewer_2.csv"
OUT = ROOT / "data" / "exp2" / "reviewer_2_江柏賢.csv"
OK, MISS = "已標片段都合理（1是0否）", "有漏標（1是0否）"
SPANS = "顯示的可疑片段與類別"

st.set_page_config(page_title="實驗二評分", layout="centered")


def has_spans(r) -> bool:
    return r[SPANS].strip() not in ("", "未標示")


def is_done(r) -> bool:
    return bool(r[MISS]) and (bool(r[OK]) or not has_spans(r))


# Review mode (run with `-- --review`): after round 1, show only the cases where
# this rater and the AI rater differ, with the AI's score and note. Round 1 is
# kept in reviewer_2_江柏賢_round1.csv so both rounds can be reported.
# Discuss mode (`-- --discuss`): same idea, against the other human rater's
# round 1 (reviewer_1_initial.csv); the previous answers are kept in _round2.csv.
DISCUSS = "--discuss" in sys.argv
REVIEW = "--review" in sys.argv or DISCUSS
if DISCUSS:
    AI_FILE = ROOT / "data" / "exp2" / "reviewer_1_initial.csv"
    ROUND1 = ROOT / "data" / "exp2" / "reviewer_2_江柏賢_round2.csv"
    WHO = "吳則顯"
else:
    AI_FILE = ROOT / "data" / "exp2" / "reviewer_ai_claude.csv"
    ROUND1 = ROOT / "data" / "exp2" / "reviewer_2_江柏賢_round1.csv"
    WHO = "AI 評分者"

if "df" not in st.session_state:
    df = pd.read_csv(OUT if OUT.exists() else SHEET, encoding="utf-8-sig", dtype=str).fillna("")
    st.session_state.df = df
    if REVIEW:
        if not ROUND1.exists():
            df.to_csv(ROUND1, index=False, encoding="utf-8-sig")
        r1 = pd.read_csv(ROUND1, encoding="utf-8-sig", dtype=str).fillna("")
        ai = pd.read_csv(AI_FILE, encoding="utf-8-sig", dtype=str).fillna("")
        st.session_state.ai = ai
        st.session_state.rows = [k for k in range(len(df))
                                 if (r1.at[k, OK], r1.at[k, MISS]) != (ai.at[k, OK], ai.at[k, MISS])]
    else:
        st.session_state.rows = list(range(len(df)))
    todo = [p for p, k in enumerate(st.session_state.rows) if not is_done(df.iloc[k])]
    st.session_state.pos = todo[0] if todo else 0
df = st.session_state.df
rows = st.session_state.rows


def set_value(col, value):
    i = rows[st.session_state.pos]
    df.at[i, col] = value
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    if REVIEW:
        st.session_state.seen = st.session_state.get("seen", set()) | {(i, col)}
        need = {OK, MISS} if has_spans(df.iloc[i]) else {MISS}
        if not need - {c for k, c in st.session_state.seen if k == i} and st.session_state.pos < len(rows) - 1:
            st.session_state.pos += 1
    elif is_done(df.iloc[i]):
        later = [p for p in range(st.session_state.pos + 1, len(rows)) if not is_done(df.iloc[rows[p]])]
        if later:
            st.session_state.pos = later[0]


pos = st.session_state.pos
i = rows[pos]
row = df.iloc[i]
if REVIEW:
    st.progress((pos + 1) / len(rows), text=f"{'討論' if DISCUSS else '第二輪'}：只看跟{WHO}不同的 {len(rows)} 則"
                                            f"（第 {pos + 1} 則）")
else:
    n_done = sum(is_done(df.iloc[k]) for k in rows)
    st.progress(n_done / len(rows), text=f"已完成 {n_done} / {len(rows)}")
nav = st.columns([1, 3, 1])
if nav[0].button("← 上一則", disabled=pos == 0, use_container_width=True):
    st.session_state.pos -= 1
    st.rerun()
nav[1].markdown(f"<div style='text-align:center;font-size:1.2rem'><b>編號 {row['編號']}</b>"
                f"{'　✅' if is_done(row) else ''}</div>", unsafe_allow_html=True)
if nav[2].button("下一則 →", disabled=pos == len(rows) - 1, use_container_width=True):
    st.session_state.pos += 1
    st.rerun()

msg = row["訊息"].removeprefix("訊息：")
st.markdown(f"<div style='white-space:pre-wrap;line-height:1.7;border:1px solid rgba(128,128,128,.35);"
            f"border-radius:10px;padding:.8rem 1rem'>{html.escape(msg)}</div>", unsafe_allow_html=True)
st.markdown(f"**模型分類**：{row['模型分類']}　**風險**：{row['風險']}")
st.markdown("**模型標出的可疑片段**")
if has_spans(row):
    for line in row[SPANS].splitlines():
        st.markdown(f"- {html.escape(line)}")
else:
    st.caption("模型沒有標出任何片段")


def two_buttons(col, yes_key, no_key, yes_word="是", no_word="否"):
    cols = st.columns(2)
    for c, (val, key, word) in zip(cols, (("1", yes_key, yes_word), ("0", no_key, no_word))):
        if c.button(f"{key}　{word}", key=f"{col}{i}{val}", shortcut=key, use_container_width=True,
                    type="primary" if row[col] == val else "secondary"):
            set_value(col, val)
            st.rerun()


if REVIEW:
    a = st.session_state.ai.iloc[i]
    yn = {"1": "是", "0": "否", "": "（不適用）"}
    prev = pd.read_csv(ROUND1, encoding="utf-8-sig", dtype=str).fillna("").iloc[i]
    st.info(f"**{WHO}的看法**：片段都合理 {yn[a[OK]]}、有漏標 {yn[a[MISS]]}"
            + (f"\n\n理由：{a['備註']}" if a["備註"] else "\n\n（沒有寫理由）")
            + f"\n\n你上一輪：片段都合理 {yn[prev[OK]]}、有漏標 {yn[prev[MISS]]}。"
              + ("規則：類別標錯也算「不合理」。" if DISCUSS else "")
              + "照你自己的判斷，維持或改都可以。")

st.divider()
if has_spans(row):
    st.markdown("**標出的片段都合理嗎？**（每一段都真的可疑）")
    two_buttons(OK, "1", "2")
else:
    st.caption("沒有片段，「都合理」留空。")
st.markdown("**有漏標嗎？**（還有明顯可疑的句子沒被標出來）")
two_buttons(MISS, "3", "4", "有漏標", "沒有漏標")
st.caption("快捷鍵：1 合理　2 不合理　3 有漏標　4 沒有漏標")

if REVIEW and pos == len(rows) - 1:
    st.success("這是最後一則。按完就完成了，結果已自動存檔。")
elif not REVIEW and sum(is_done(df.iloc[k]) for k in rows) == len(rows):
    st.success(f"全部完成！已存到 {OUT.relative_to(ROOT)}")
