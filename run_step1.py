# ---------- dataset importing and assembly ----------
from dedup_project import (
    choose_signature_length,
    make_dataset,
    shingles,
    split_ids,
)

docs, known = make_dataset()
sets = [shingles(d) for d in docs]
cfg, val, test = split_ids(len(docs))

chosen, table = choose_signature_length(
    sets, cfg, lengths=[32, 64, 128, 256], time_budget_s=10.0
)
print(table)
print("chosen:", chosen)
table.to_csv("table_7_1_signature_length.csv", index=False)