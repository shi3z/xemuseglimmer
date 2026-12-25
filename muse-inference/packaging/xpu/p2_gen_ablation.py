import json, sys
G = [(a, min(a + 3, 51)) for a in range(0, 52, 4)]; cfgs = [dict(name="none", rules="none@0"), dict(name="all", rules="all@*"), dict(name="gate+up", rules="gate,up@*")]
for t in ["gate", "up", "down", "q", "k", "v", "o", "ag"]:
    for a, b in G: cfgs.append(dict(name=f"{t}@{a}-{b}", rules=f"{t}@{a}-{b}"))
json.dump(cfgs, open(sys.argv[1], "w"), indent=0); print(len(cfgs))
