"""以 Cofacts 查核資料庫 BGE 向量訓練三類輕量分類器，並嚴格防外洩評估正式測試集。

訓練資料來源：
- data/factcheck_db/entries.parquet（以 article_id 去重）
- data/factcheck_db/vectors.npy（BAAI/bge-small-zh-v1.5，512 維）
- data/raw/{articles,categories,article_categories}.{csv,parquet}

防外洩三層過濾（針對全部 label_set_300.csv 300 則與 dev_human.jsonl 85 則）：
1. 排除所有測試與開發集 ID。
2. 排除原始、清理與遮蔽後文字完全相同的訊息。
3. 排除與任一測試／開發訊息（原文或遮蔽後文字）之 BGE 餘弦相似度 >= 0.90 的近似轉傳副本。

模型選型只在 85 則開發集進行；定案後才單次評估 272 則（與原 211 則）正式測試集。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from clean_cofacts_sample import clean_text  # noqa: E402
from label_cofacts_sample import MASKED_FIELDS, SCAM_REVIEW_SIGNALS, read_table  # noqa: E402
from make_label_set import mask  # noqa: E402
from run_gemini_zero_shot import redact  # noqa: E402
from train_svm_baseline import LABELS, evaluate, read_dataset, text_key  # noqa: E402

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
MAX_CHARS = 500
NEAR_DUP_THRESHOLD = 0.90
MASK_MARKERS = re.compile(r"\[(?:網址|地址|電話|帳號|電子郵件|號碼|編號)\]")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def has_visible_text(text: str) -> bool:
    return any(ch.isalnum() for ch in MASK_MARKERS.sub("", MASKED_FIELDS.sub("", text)))


def load_articles_by_ids(wanted: set[str]) -> dict[str, str]:
    csv.field_size_limit(2**31 - 1)
    remaining = set(wanted)
    found: dict[str, str] = {}
    for row in read_table("articles", ["id", "text"]):
        aid = row["id"]
        if aid in remaining and row["text"] and row["text"].strip():
            found[aid] = row["text"]
            remaining.remove(aid)
            if not remaining:
                break
    if remaining:
        raise ValueError(f"本機 Cofacts 原始資料缺少 {len(remaining)} 則所需訊息")
    return found


def load_scam_article_ids() -> tuple[dict[str, str], set[str]]:
    cat_titles = {row["id"]: row["title"] for row in read_table("categories", ["id", "title"])}
    scam_cats = {cid: title for cid, title in cat_titles.items() if "詐騙" in title or "詐欺" in title}
    scam_articles = {
        row["articleId"]
        for row in read_table("article_categories", ["articleId", "categoryId", "status"])
        if row["status"] == "NORMAL" and row["categoryId"] in scam_cats
    }
    return scam_cats, scam_articles


def embed_texts(st_model, texts: list[str]) -> np.ndarray:
    clipped = [(t or "")[:MAX_CHARS] for t in texts]
    vecs = st_model.encode(
        clipped,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vecs, dtype=np.float32)


def measure_split(cases: list[dict], predicted: list[str], method: str, test_sha: str) -> dict:
    expected = [row["label"] for row in cases]
    visible = [i for i, row in enumerate(cases) if row.get("has_visible_text", has_visible_text(row["text"]))]
    res = evaluate(expected, predicted)
    if visible:
        res["visible_text_only"] = {
            "test_rows": len(visible),
            **evaluate([expected[i] for i in visible], [predicted[i] for i in visible]),
        }
    res.update({
        "method": method,
        "evaluation_split": "formal_test",
        "test_rows": len(cases),
        "test_sha256": test_sha,
        "labels": dict(Counter(expected)),
    })
    return res


def run_human_bge_cv(cases: list[dict], vecs: np.ndarray) -> dict:
    texts = [row["text"] for row in cases]
    labels = [row["label"] for row in cases]
    groups = [text_key(t) for t in texts]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    preds = [None] * len(cases)
    maj_preds = [None] * len(cases)
    fold_sizes = []
    for train_idx, test_idx in splitter.split(vecs, labels, groups):
        if {groups[i] for i in train_idx} & {groups[i] for i in test_idx}:
            raise ValueError("五折交叉驗證出現同文字跨折重疊")
        y_tr = [labels[i] for i in train_idx]
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(vecs[train_idx], y_tr)
        p = clf.predict(vecs[test_idx])
        maj = Counter(y_tr).most_common(1)[0][0]
        for idx, pred in zip(test_idx, p):
            preds[idx] = str(pred)
            maj_preds[idx] = maj
        fold_sizes.append({"train": len(train_idx), "test": len(test_idx)})
    return {
        "evaluation": "exploratory_human_labels_bge_grouped_5_fold",
        "model": "LogisticRegression(C=1.0, class_weight=balanced)",
        "embedding_model": MODEL_NAME,
        "grouping": "same normalized masked input",
        "cases": len(cases),
        "label_counts": dict(Counter(labels)),
        "fold_sizes": fold_sizes,
        "bge_logreg": evaluate(labels, preds),
        "majority": evaluate(labels, maj_preds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-dir", type=Path, default=ROOT / "data" / "factcheck_db")
    parser.add_argument("--assignments", type=Path, default=ROOT / "experiments" / "label_set_300.csv")
    parser.add_argument("--dev-file", type=Path, default=ROOT / "data" / "processed" / "classifier_data_v1" / "dev_human.jsonl")
    parser.add_argument("--test-272", type=Path, default=ROOT / "data" / "processed" / "experiment1_formal_272_v1" / "formal_test.jsonl")
    parser.add_argument("--test-211", type=Path, default=ROOT / "data" / "processed" / "experiment1_formal_v1" / "formal_test.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed" / "bge_classifier_v1")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "bge_cofacts_v1")
    args = parser.parse_args()

    t0 = time.monotonic()

    print("1) 讀取 factcheck_db 與 Cofacts 詐騙分類表...", flush=True)
    df = pd.read_parquet(args.db_dir / "entries.parquet", columns=["article_id", "message", "verdict"])
    vecs_all = np.load(args.db_dir / "vectors.npy")
    assert len(df) == len(vecs_all), f"entries ({len(df)}) != vectors ({len(vecs_all)})"
    assert df.groupby("article_id")["message"].nunique().max() == 1, "同一 article_id 出現不同 message"

    first_rows = df.drop_duplicates("article_id", keep="first")
    first_idx = first_rows.index.to_numpy()
    verdicts_by_art = df.groupby("article_id")["verdict"].agg(set).to_dict()
    scam_cats, scam_articles = load_scam_article_ids()
    print(f"   資料庫總列數={len(df):,}，不重複 article_id={len(first_rows):,}，詐騙分類={scam_cats}", flush=True)

    print("2) 載入固定 300 則與開發集 85 則（建立三層防外洩名單）...", flush=True)
    with args.assignments.open(encoding="utf-8-sig", newline="") as f:
        ls300_ids = {r["id"] for r in csv.DictReader(f)}
    dev_rows = read_dataset(args.dev_file, "human_review")
    dev_ids = {r["id"] for r in dev_rows}
    test_272 = read_dataset(args.test_272, "human_review", allow_duplicate_text=True)
    test_211 = read_dataset(args.test_211, "human_review", allow_duplicate_text=True) if args.test_211.is_file() else None

    all_forbidden_ids = ls300_ids | dev_ids
    forbidden_raw = load_articles_by_ids(all_forbidden_ids)

    forbidden_raw_keys = set()
    forbidden_clean_keys = set()
    forbidden_masked_visible_keys = set()
    forbidden_embed_texts = []

    for aid in sorted(all_forbidden_ids):
        raw_t = forbidden_raw[aid]
        clean_t = clean_text(raw_t)
        masked_t = redact(mask(raw_t))
        forbidden_raw_keys.add(text_key(raw_t))
        forbidden_clean_keys.add(text_key(clean_t))
        if has_visible_text(masked_t):
            forbidden_masked_visible_keys.add(text_key(masked_t))
        forbidden_embed_texts.append(raw_t)
        if masked_t != raw_t and has_visible_text(masked_t):
            forbidden_embed_texts.append(masked_t)

    dev_masked_texts = []
    for row in dev_rows:
        m_txt = redact(mask(forbidden_raw[row["id"]]))
        dev_masked_texts.append(m_txt)
        forbidden_clean_keys.add(text_key(row["text"]))
        if has_visible_text(m_txt):
            forbidden_masked_visible_keys.add(text_key(m_txt))

    print("3) 依弱標籤規則與第 1、2 層防外洩篩選訓練候選...", flush=True)
    drop_stats = Counter()
    keep_indices = []
    keep_labels = []
    keep_ids = []

    for pos, row in zip(first_idx, first_rows.itertuples(index=False)):
        aid = row.article_id
        msg = row.message or ""
        if aid in all_forbidden_ids:
            drop_stats["layer1_forbidden_id"] += 1
            continue
        vset = verdicts_by_art[aid]
        is_scam = aid in scam_articles
        if {"RUMOR", "NOT_RUMOR"} <= vset:
            drop_stats["weak_conflict_verdict"] += 1
            continue
        if "RUMOR" in vset:
            if is_scam:
                lbl = "scam"
            else:
                if any(pat.search(msg) for _, pat in SCAM_REVIEW_SIGNALS):
                    drop_stats["weak_ambig_scam_signal"] += 1
                    continue
                lbl = "rumor"
        elif "NOT_RUMOR" in vset and not is_scam:
            lbl = "normal"
        else:
            drop_stats["weak_opinionated_or_ambig"] += 1
            continue

        raw_k = text_key(msg)
        clean_k = text_key(clean_text(msg))
        masked_msg = redact(mask(msg))
        if not has_visible_text(masked_msg):
            drop_stats["no_visible_text"] += 1
            continue
        if (
            raw_k in forbidden_raw_keys
            or clean_k in forbidden_clean_keys
            or text_key(masked_msg) in forbidden_masked_visible_keys
        ):
            drop_stats["layer2_exact_text_overlap"] += 1
            continue

        keep_indices.append(int(pos))
        keep_labels.append(lbl)
        keep_ids.append(aid)

    print(f"   通過第 1、2 層候選數={len(keep_indices):,}，排除統計={dict(drop_stats)}", flush=True)

    print(f"4) 載入 {MODEL_NAME} 並計算測試／開發集向量與第 3 層近似重複過濾 (>= {NEAR_DUP_THRESHOLD})...", flush=True)
    from sentence_transformers import SentenceTransformer

    st_model = SentenceTransformer(MODEL_NAME)
    forbidden_vecs = embed_texts(st_model, forbidden_embed_texts)

    cand_vecs = vecs_all[keep_indices].astype(np.float32)
    norms = np.linalg.norm(cand_vecs, axis=1, keepdims=True)
    cand_vecs = cand_vecs / np.clip(norms, 1e-12, None)

    max_sims = np.empty(len(cand_vecs), dtype=np.float32)
    chunk = 8192
    for start in range(0, len(cand_vecs), chunk):
        end = min(start + chunk, len(cand_vecs))
        sims = cand_vecs[start:end] @ forbidden_vecs.T
        max_sims[start:end] = sims.max(axis=1)

    near_dup_mask = max_sims >= NEAR_DUP_THRESHOLD
    drop_stats["layer3_near_dup_ge_0.90"] = int(near_dup_mask.sum())
    keep_mask = ~near_dup_mask

    X_train = cand_vecs[keep_mask]
    y_train = [lbl for lbl, ok in zip(keep_labels, keep_mask) if ok]
    train_ids = [aid for aid, ok in zip(keep_ids, keep_mask) if ok]
    max_sim_after = float(max_sims[keep_mask].max()) if keep_mask.any() else 0.0
    train_label_dist = dict(Counter(y_train))
    print(
        f"   第 3 層排除近似重複={drop_stats['layer3_near_dup_ge_0.90']:,}，"
        f"最終乾淨訓練集={len(y_train):,} {train_label_dist}，剩餘最大相似度={max_sim_after:.4f}",
        flush=True,
    )
    assert max_sim_after < NEAR_DUP_THRESHOLD, "Anti-leakage assertion failed!"

    print("5) 編碼開發集 (85) 與正式測試集遮蔽文字...", flush=True)
    X_dev = embed_texts(st_model, dev_masked_texts)
    y_dev = [row["label"] for row in dev_rows]
    X_test_272 = embed_texts(st_model, [row["text"] for row in test_272])
    X_test_211 = embed_texts(st_model, [row["text"] for row in test_211]) if test_211 else None

    print("6) 僅在 85 則開發集進行模型與超參數選型...", flush=True)
    candidates = []
    for c_val in (0.05, 0.1, 0.5, 1.0, 2.0, 5.0):
        for cw in ("balanced", None):
            candidates.append((
                f"logreg_C{c_val}_cw{cw}",
                LogisticRegression(C=c_val, class_weight=cw, max_iter=1000, random_state=42),
            ))
    for c_val in (0.01, 0.05, 0.1, 0.5, 1.0, 2.0):
        for cw in ("balanced", None):
            candidates.append((
                f"linearsvc_C{c_val}_cw{cw}",
                LinearSVC(C=c_val, class_weight=cw, dual="auto", max_iter=10000, random_state=42),
            ))

    dev_board = []
    best_name = None
    best_model = None
    best_key = None

    for name, clf in candidates:
        clf.fit(X_train, y_train)
        pred_dev = clf.predict(X_dev).tolist()
        m = evaluate(y_dev, pred_dev)
        scam_rec = float(m["classification_report"]["scam"]["recall"])
        dev_board.append({
            "name": name,
            "accuracy": round(m["accuracy"], 4),
            "macro_f1": round(m["macro_f1"], 4),
            "scam_recall": round(scam_rec, 4),
            "rumor_recall": round(float(m["classification_report"]["rumor"]["recall"]), 4),
            "normal_recall": round(float(m["classification_report"]["normal"]["recall"]), 4),
        })
        rank_key = (m["macro_f1"], scam_rec, m["accuracy"])
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_name = name
            best_model = clf

    dev_board.sort(key=lambda x: (x["macro_f1"], x["scam_recall"], x["accuracy"]), reverse=True)
    dev_winner_metrics = evaluate(y_dev, best_model.predict(X_dev).tolist())

    print("7) 單次正式評估測試集並執行探索性人工標籤五折交叉驗證...", flush=True)
    pred_272 = best_model.predict(X_test_272).tolist()
    metrics_272 = measure_split(test_272, pred_272, f"bge_{best_name}", sha256_file(args.test_272))
    cv_272 = run_human_bge_cv(test_272, X_test_272)

    metrics_211 = None
    pred_211 = None
    cv_211 = None
    if test_211 is not None and X_test_211 is not None:
        pred_211 = best_model.predict(X_test_211).tolist()
        metrics_211 = measure_split(test_211, pred_211, f"bge_{best_name}", sha256_file(args.test_211))
        cv_211 = run_human_bge_cv(test_211, X_test_211)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "embedding_model": MODEL_NAME,
            "max_chars": MAX_CHARS,
            "labels": LABELS,
            "train_rows": len(y_train),
            "train_label_dist": train_label_dist,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        args.model_dir / "bge_classifier.joblib",
        compress=3,
    )

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "embedding_model": MODEL_NAME,
        "max_chars": MAX_CHARS,
        "selected_model": best_name,
        "anti_leakage": {
            "db_total_rows": int(len(df)),
            "db_unique_articles": int(len(first_rows)),
            "forbidden_ids_count": len(all_forbidden_ids),
            "near_dup_cosine_threshold": NEAR_DUP_THRESHOLD,
            "dropped_counts": dict(drop_stats),
            "final_train_rows": len(y_train),
            "final_train_label_dist": train_label_dist,
            "max_cosine_sim_to_forbidden_after_filter": round(max_sim_after, 6),
            "train_ids_overlap_with_forbidden": len(set(train_ids) & all_forbidden_ids),
            "input_note": "訓練集沿用查核資料庫現成原文 BGE 向量；開發集與正式測試集使用與實驗一相同的遮蔽文字計算 BGE 向量。",
        },
        "dev_85_winner": dev_winner_metrics,
        "dev_85_leaderboard": dev_board,
        "formal_test_272": metrics_272,
        "formal_test_211": metrics_211,
        "exploratory_human_bge_cv_272": cv_272,
        "exploratory_human_bge_cv_211": cv_211,
    }

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "predictions_272.json").write_text(
        json.dumps(
            [{"id": r["id"], "predicted_label": p} for r, p in zip(test_272, pred_272)],
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    if test_211 is not None and pred_211 is not None:
        (args.output_dir / "predictions_211.json").write_text(
            json.dumps(
                [{"id": r["id"], "predicted_label": p} for r, p in zip(test_211, pred_211)],
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    print(f"完成：{best_name}，272 則準確率 {metrics_272['accuracy']:.1%}，Macro-F1 {metrics_272['macro_f1']:.3f}。", flush=True)


if __name__ == "__main__":
    main()
