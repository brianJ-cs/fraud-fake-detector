"""Click-only (or keyboard) rating page for experiment 2: the 50 scam-span cases.

Run:  streamlit run scripts/rate_exp2.py --server.headless true

Reads data/exp2/reviewer_2.csv (from 吳則顯) and saves every click to
data/exp2/reviewer_2_江柏賢.csv with the same columns. Runs only on this computer.

Keys:  1 / 2  = 已標片段都合理：是 / 否   (skipped for cases with no span shown)
       3 / 4  = 有漏標：是 / 否
"""
import html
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


if "df" not in st.session_state:
    df = pd.read_csv(OUT if OUT.exists() else SHEET, encoding="utf-8-sig", dtype=str).fillna("")
    st.session_state.df = df
    todo = [k for k in range(len(df)) if not is_done(df.iloc[k])]
    st.session_state.i = todo[0] if todo else 0
df = st.session_state.df


def set_value(col, value):
    i = st.session_state.i
    df.at[i, col] = value
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    if is_done(df.iloc[i]):
        later = [k for k in range(i + 1, len(df)) if not is_done(df.iloc[k])]
        if later:
            st.session_state.i = later[0]


n_done = sum(is_done(df.iloc[k]) for k in range(len(df)))
st.progress(n_done / len(df), text=f"已完成 {n_done} / {len(df)}")

i = st.session_state.i
row = df.iloc[i]
nav = st.columns([1, 3, 1])
if nav[0].button("← 上一則", disabled=i == 0, use_container_width=True):
    st.session_state.i -= 1
    st.rerun()
nav[1].markdown(f"<div style='text-align:center;font-size:1.2rem'><b>編號 {row['編號']}</b>"
                f"{'　✅' if is_done(row) else ''}</div>", unsafe_allow_html=True)
if nav[2].button("下一則 →", disabled=i == len(df) - 1, use_container_width=True):
    st.session_state.i += 1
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


st.divider()
if has_spans(row):
    st.markdown("**標出的片段都合理嗎？**（每一段都真的可疑）")
    two_buttons(OK, "1", "2")
else:
    st.caption("沒有片段，「都合理」留空。")
st.markdown("**有漏標嗎？**（還有明顯可疑的句子沒被標出來）")
two_buttons(MISS, "3", "4", "有漏標", "沒有漏標")
st.caption("快捷鍵：1 合理　2 不合理　3 有漏標　4 沒有漏標")

if n_done == len(df):
    st.success(f"全部完成！已存到 {OUT.relative_to(ROOT)}")
