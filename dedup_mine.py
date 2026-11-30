from dedup_project import (
    estimate_jaccard,
    exact_jaccard,
    make_dataset,
    minhash_signatures,
    shingles,
)

docs, known = make_dataset()
sets = [shingles(d) for d in docs]
print(len(sets[0]))                     # about 198 for k=3
sigs = minhash_signatures(sets, 128)
print(sigs.shape)                       # (400, 128)
a, b = sorted(known)[0]                 # a known original/copy pair
print(exact_jaccard(sets[a], sets[b]), estimate_jaccard(sigs[a], sigs[b]))