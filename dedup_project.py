"""
Near-duplicate detection: MinHash + LSH, with budget-aware parameter selection.

What is already done here (mechanical parts):
dataset generation, exact Jaccard, metrics, timing, plotting, experiment flow.
shingles, minhash_signatures, lsh_candidates, choose_signature_length, choose_banding.
Reference for the maths: Leskovec, Rajaraman, Ullman, Mining of Massive Datasets, ch. 3.
"""

import random, time, itertools, tracemalloc, zlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEED = 42
THRESHOLD = 0.5  # Jaccard similarity that counts as "near duplicate"
SHINGLE_K = 3  # words per shingle; change and compare with character shingles



# ---------- dataset importing and assembly ----------
def make_dataset(
    n_original=200, n_edited=100, n_unrelated=100, doc_len=200, seed=SEED
):
    """Random-word documents. Edited copies change ~5-30% of words. Returns (docs, true_pairs)."""
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(5000)]
    docs, source = [], {}
    for _ in range(n_original):
        docs.append(" ".join(rng.choices(vocab, k=doc_len)))
    for i in range(n_edited):
        words = docs[i].split()
        rate = rng.uniform(0.05, 0.30)
        words = [
            rng.choice(vocab) if rng.random() < rate else w for w in words
        ]
        source[len(docs)] = i
        docs.append(" ".join(words))
    for _ in range(n_unrelated):
        docs.append(" ".join(rng.choices(vocab, k=doc_len)))
    known_copies = {tuple(sorted((a, b))) for a, b in source.items()}
    return docs, known_copies


def split_ids(n, seed=SEED):
    ids = list(range(n))
    random.Random(seed).shuffle(ids)
    a, b = int(0.4 * n), int(0.7 * n)
    return ids[:a], ids[a:b], ids[b:]  # config-selection, validation, test


# ---------- core code ----------
def shingles(text, k=SHINGLE_K):
    """Return unique, lowercase word k-shingles."""
    if k < 1:
        raise ValueError("k must be a positive integer")
    words = text.lower().split()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def minhash_signatures(shingle_sets, num_perm, seed=SEED):
    """Return deterministic MinHash signatures with shape (n_docs, num_perm)."""
    if num_perm < 1:
        raise ValueError("num_perm must be positive")

    prime = 2**31 - 1
    rng = np.random.default_rng(seed)
    a = rng.integers(1, prime, size=num_perm, dtype=np.int64)
    b = rng.integers(0, prime, size=num_perm, dtype=np.int64)
    signatures = np.full((len(shingle_sets), num_perm), prime, dtype=np.int64)

    for i, shingleset in enumerate(shingle_sets):
        if not shingleset:
            continue
        x = np.fromiter(
            (
                zlib.crc32(shingle.encode("utf-8")) % prime
                for shingle in shingleset
            ),
            dtype=np.int64,
            count=len(shingleset),
        )
        hashes = (a[:, None] * x[None, :] + b[:, None]) % prime
        signatures[i] = hashes.min(axis=1)
    return signatures


def estimate_jaccard(sig_a, sig_b):
    """Estimate Jaccard similarity as the fraction of matching signature entries."""
    sig_a, sig_b = np.asarray(sig_a), np.asarray(sig_b)
    if sig_a.ndim != 1 or sig_b.ndim != 1 or sig_a.shape != sig_b.shape:
        raise ValueError(
            "signatures must be one-dimensional and have equal length"
        )
    if sig_a.size == 0:
        raise ValueError("signatures must not be empty")
    prime = 2**31 - 1
    if np.all(sig_a == prime) or np.all(sig_b == prime):
        return 0.0
    return float(np.mean(sig_a == sig_b))


def lsh_candidates(signatures, bands, rows):
    """Return row-index pairs that share at least one LSH band."""
    signatures = np.asarray(signatures)
    if signatures.ndim != 2:
        raise ValueError("signatures must be a two-dimensional array")
    if bands < 1 or rows < 1:
        raise ValueError("bands and rows must be positive")
    if bands * rows > signatures.shape[1]:
        raise ValueError("bands * rows must not exceed the signature length")

    candidates = set()
    for band in range(bands):
        start = band * rows
        buckets = {}
        for doc_id, signature in enumerate(signatures):
            key = tuple(signature[start : start + rows])
            buckets.setdefault(key, []).append(doc_id)
        for doc_ids in buckets.values():
            candidates.update(itertools.combinations(doc_ids, 2))
    return candidates


def choose_signature_length(shingle_sets, ids, lengths, time_budget_s):
    """Choose the lowest-error signature length that meets the time budget.

    At most 1,000 pairs are sampled deterministically when the configuration set
    contains more pairs. Return the selected length and a results DataFrame.
    """
    ids = list(ids)
    if len(set(ids)) != len(ids):
        raise ValueError("ids must be unique")
    if any(i < 0 or i >= len(shingle_sets) for i in ids):
        raise IndexError("ids contain an index outside shingle_sets")
    if len(ids) < 2:
        raise ValueError(
            "at least two ids are required to measure estimation error"
        )
    if time_budget_s < 0:
        raise ValueError("time_budget_s must not be negative")

    pair_positions = list(itertools.combinations(range(len(ids)), 2))
    if len(pair_positions) > 1000:
        pair_rng = random.Random(SEED)
        pair_positions = pair_rng.sample(pair_positions, 1000)
    exact_scores = [
        exact_jaccard(shingle_sets[ids[a]], shingle_sets[ids[b]])
        for a, b in pair_positions
    ]

    results = []
    for length in lengths:
        if length < 1:
            raise ValueError("signature lengths must be positive")
        start = time.perf_counter()
        signatures = minhash_signatures([shingle_sets[i] for i in ids], length)
        elapsed = time.perf_counter() - start
        estimates = [
            estimate_jaccard(signatures[a], signatures[b])
            for a, b in pair_positions
        ]
        error = float(np.mean(np.abs(np.asarray(estimates) - exact_scores)))
        results.append(
            {
                "num_perm": length,
                "time_s": elapsed,
                "mean_absolute_error": error,
                "within_budget": elapsed <= time_budget_s,
            }
        )

    table = pd.DataFrame(results)
    eligible = table[table["within_budget"]]
    if eligible.empty:
        raise ValueError("no signature length fits within time_budget_s")
    chosen = int(
        eligible.sort_values(
            ["mean_absolute_error", "time_s"], kind="stable"
        ).iloc[0]["num_perm"]
    )
    table["selected"] = table["num_perm"] == chosen
    return chosen, table


def choose_banding(signatures, ids, truth, num_perm, options):
    """Choose the highest-F1 option with recall >= 0.9 on validation data.

    Precision is candidate precision before exact-Jaccard verification. Return
    the selected (bands, rows) and a results DataFrame.
    """
    signatures = np.asarray(signatures)
    ids = list(ids)
    if signatures.ndim != 2:
        raise ValueError("signatures must be a two-dimensional array")
    if len(set(ids)) != len(ids):
        raise ValueError("ids must be unique")
    if any(i < 0 or i >= signatures.shape[0] for i in ids):
        raise IndexError("ids contain an index outside signatures")
    if num_perm < 1 or num_perm > signatures.shape[1]:
        raise ValueError("num_perm must fit the available signature columns")

    valid_options = []
    for bands, rows in options:
        if bands < 1 or rows < 1:
            raise ValueError("band and row counts must be positive")
        if bands * rows <= num_perm and (bands, rows) not in valid_options:
            valid_options.append((bands, rows))
    if not valid_options:
        raise ValueError(
            "options must include at least one setting with bands * rows <= num_perm"
        )

    id_set = set(ids)
    validation_truth = {
        tuple(sorted((i, j))) for i, j in truth if i in id_set and j in id_set
    }
    subset = signatures[np.asarray(ids, dtype=np.intp), :num_perm]
    results = []
    for bands, rows in valid_options:
        local_candidates = lsh_candidates(subset, bands, rows)
        candidates = {
            tuple(sorted((ids[i], ids[j]))) for i, j in local_candidates
        }
        true_positives = len(candidates & validation_truth)
        precision = true_positives / len(candidates) if candidates else 0.0
        recall = (
            true_positives / len(validation_truth) if validation_truth else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        results.append(
            {
                "bands": bands,
                "rows": rows,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "candidates": len(candidates),
            }
        )

    table = pd.DataFrame(results)
    eligible = table[table["recall"] >= 0.9]
    if eligible.empty:
        raise ValueError("no banding option achieves recall >= 0.9")
    best = eligible.sort_values(
        ["f1", "precision", "candidates"],
        ascending=[False, False, True],
        kind="stable",
    ).iloc[0]
    chosen = (int(best["bands"]), int(best["rows"]))
    table["selected"] = (table["bands"] == chosen[0]) & (
        table["rows"] == chosen[1]
    )
    return chosen, table


# ---------- evaluation (done) ----------
def exact_jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def true_pairs(shingle_sets, ids, threshold=THRESHOLD):
    ids = sorted(ids)
    return {
        (i, j)
        for i, j in itertools.combinations(ids, 2)
        if exact_jaccard(shingle_sets[i], shingle_sets[j]) >= threshold
    }


def prf(candidates, truth, ids, shingle_sets, threshold=THRESHOLD):
    """Candidates are verified with exact Jaccard, then compared with ground truth."""
    s = set(ids)
    cand = {(i, j) for i, j in candidates if i in s and j in s}
    found = {
        (i, j)
        for i, j in cand
        if exact_jaccard(shingle_sets[i], shingle_sets[j]) >= threshold
    }
    tp = len(found & truth)
    precision_raw = tp / len(cand) if cand else 0.0  # before verification
    recall = tp / len(truth) if truth else 0.0
    f1 = (
        2 * precision_raw * recall / (precision_raw + recall)
        if (precision_raw + recall)
        else 0.0
    )
    return dict(
        precision=precision_raw, recall=recall, f1=f1, candidates=len(cand)
    )


def timed(fn, *args, **kw):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return out, dt, peak


def bar_chart(df, x, y, title, path):
    ax = df.plot(x=x, y=y, kind="bar", legend=False, title=title)
    ax.set_ylabel(y)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_s_curve(settings=((20, 5), (10, 10)), path="fig1_scurve.png"):
    """Figure 1 in the report: P(candidate) = 1 - (1 - s^r)^b."""
    x = np.linspace(0, 1, 200)
    for b, r in settings:
        plt.plot(x, 1 - (1 - x**r) ** b, label=f"b={b}, r={r}")
    plt.xlabel("Jaccard similarity s")
    plt.ylabel("P(pair becomes a candidate)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def line_chart(df, x, y, title, path):
    """Use for: F1 vs bands, error vs signature length, time vs candidate pairs."""
    ax = df.plot(x=x, y=y, marker="o", legend=False, title=title)
    ax.set_ylabel(y)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ---------- experiment flow (complete for the report) ----------
if __name__ == "__main__":
    docs, known = make_dataset()
    sets = [shingles(d) for d in docs]
    print(len(sets[0]))  # about 198 for k=3
    sigs = minhash_signatures(sets, 128)
    print(sigs.shape)  # (400, 128)
    a, b = sorted(known)[0]  # a known original/copy pair
    print(exact_jaccard(sets[a], sets[b]), estimate_jaccard(sigs[a], sigs[b]))
    # cfg_ids, val_ids, test_ids = split_ids(len(docs))
    # 1) choose_signature_length(...) on cfg_ids        -> budget-aware signature length
    # 2) choose_banding(...) on val_ids                 -> modified LSH setting
    # 3) run the four configurations on test_ids, timing each with timed(...)
    # 4) repeat step 3 with word shingles and character shingles (report section 7.4)
    # 5) compare your MinHash and LSH output with datasketch on the same documents (7.5)
    # 6) save tables with pandas (to_csv) and charts: plot_s_curve(), then line_chart(...) for
    #    F1 vs bands, error vs signature length, time vs candidate pairs (7.6)
