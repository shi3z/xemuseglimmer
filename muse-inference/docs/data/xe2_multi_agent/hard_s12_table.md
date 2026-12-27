| method | acc (95% Wilson) | vs single (paired: wins/losses, exact McNemar p) | tokens/prob | wall s/prob | est. GPU cost/prob | recovery (first wrong -> final right) |
|---|---|---|---|---|---|---|
| single | 46% [33,60] (22/48) | - | 1442 | 63 | 1500 | 0/26 |
| parallel | 67% [53,78] (32/48) | 11/1, p=0.01 | 4356 | 76 | 4533 | 3/19 |
| genver | 60% [46,73] (29/48) | 9/2, p=0.07 | 3112 | 144 | 3332 | 5/24 |
| debate | 75% [61,85] (36/48) | 15/1, p=0.00 | 4821 | 161 | 5122 | 16/27 |
| hier_nover | 75% [61,85] (36/48) | 15/1, p=0.00 | 5035 | 112 | 5348 | 12/24 |
| tree | 69% [55,80] (33/48) | 14/3, p=0.01 | 5817 | 144 | 6253 | 13/24 |
