import itertools

import pandas as pd

from dedup_project import (
    estimate_jaccard,
    exact_jaccard,
    lsh_candidates,
    make_dataset,
    minhash_signatures,
    shingles,
    split_ids,
    timed,
    true_pairs,
)

docs, known = make_dataset()
sets = [shingles(d) for d in docs]
cfg, val, test = split_ids(len(docs))
test = sorted(test)

truth = true_pairs(sets, test)
sigs = minhash_signatures(sets, 256)
sub = sigs[test]


def metrics(found, truth):
    tp = len(found & truth)
    p = tp / len(found) if found else 0.0
    r = tp / len(truth) if truth else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


rows = []

found_a, t_a, _ = timed(true_pairs, sets, test)
p, r, f1 = metrics(found_a, truth)
rows.append(["brute_force_exact", p, r, f1, len(found_a), t_a])


def minhash_only():
    found = set()
    for i, j in itertools.combinations(range(len(test)), 2):
        if estimate_jaccard(sub[i], sub[j]) >= 0.5:
            found.add((test[i], test[j]))
    return found


found_b, t_b, _ = timed(minhash_only)
p, r, f1 = metrics(found_b, truth)
rows.append(["minhash_only", p, r, f1, len(found_b), t_b])

local_cands, t_lsh, _ = timed(lsh_candidates, sub, 64, 4)
cands = {(test[i], test[j]) for i, j in local_cands}

found_c = {(i, j) for i, j in cands
        if exact_jaccard(sets[i], sets[j]) >= 0.5}
p, r, f1 = metrics(found_c, truth)
rows.append(["lsh_verified", p, r, f1, len(found_c), t_lsh])

p, r, f1 = metrics(cands, truth)
rows.append(["lsh_raw", p, r, f1, len(cands), t_lsh])

table = pd.DataFrame(
    rows, columns=["config", "precision", "recall", "f1",
                "pairs_found", "time_s"])
print(table)
print("true pairs in test:", len(truth))
table.to_csv("table_7_3_four_way.csv", index=False)