"""Creates a SYNTHETIC flow-like csv, only to smoke-test the pipeline.
Results from this file are meaningless and must never appear in the paper."""
import numpy as np, pandas as pd, sys
rng = np.random.default_rng(0)
n, d = 12000, 20
cats = ["normal"]*6 + ["dos","dos","probe","exploit","backdoor","worms"]
rows=[]
for c in ["normal","dos","probe","exploit","backdoor","worms"]:
    k = {"normal":6000,"dos":2500,"probe":1500,"exploit":1500,"backdoor":300,"worms":200}[c]
    shift = {"normal":0,"dos":1.5,"probe":1.0,"exploit":0.8,"backdoor":0.6,"worms":2.0}[c]
    A = rng.normal(0,1,(k,d)); A[:, :6] += shift*np.sign(rng.normal(size=6))
    df = pd.DataFrame(A, columns=[f"f{i}" for i in range(d)])
    df["proto"] = rng.choice(["tcp","udp","icmp"], k); df["attack_cat"] = c.capitalize()
    df["label"] = int(c!="normal"); rows.append(df)
out = pd.concat(rows).sample(frac=1, random_state=0).reset_index(drop=True)
out.insert(0,"id",range(len(out)))
out.to_csv(sys.argv[1] if len(sys.argv)>1 else "demo_unsw_like.csv", index=False)
print(out.shape)
