from dedup_project import (
    choose_banding,
    make_dataset,
    minhash_signatures,
    shingles,
    split_ids,
    true_pairs,
)

docs, known = make_dataset()
sets = [shingles(d) for d in docs]
cfg, val, test = split_ids(len(docs))

sigs = minhash_signatures(sets, 256)
truth_val = true_pairs(sets, val)

options = [(64, 4), (32, 8), (20, 5), (16, 16), (10, 10), (8, 32)]
chosen, table = choose_banding(sigs, val, truth_val, 256, options)
print(table)
print("chosen (bands, rows):", chosen)
table.to_csv("table_7_2_banding.csv", index=False)