# pandas vs PySpark benchmark

| Size (yr) | Engine | Wall s | Peak MB | Station-days | Episode days | Compute s |
|---|---|---|---|---|---|---|
| 1 | pandas | 0.86 | 225.0 | 23,491 | 157 | 0.78 |
| 1 | spark | 7.22 | 1079.9 | 23,491 | 157 | 6.7 |
| 3 | pandas | 2.38 | 641.5 | 70,690 | 1,416 | 2.23 |
| 3 | spark | 6.3 | 1539.7 | 70,689 | 1,416 | 5.77 |
| 5 | pandas | 3.71 | 983.9 | 115,126 | 2,231 | 3.53 |
| 5 | spark | 6.85 | 1567.2 | 115,125 | 2,231 | 6.27 |
| 10 | pandas | 7.18 | 1554.9 | 220,965 | 4,281 | 6.89 |
| 10 | spark | 9.55 | 1742.8 | 220,965 | 4,281 | 8.89 |

## Result agreement
| Size | Engines | Episodes match | Detail |
|---|---|---|---|
| 1 | pandas vs spark | yes | 23,491 shared station-days, 0 episode-label diffs, 0+0 boundary-only days |
| 3 | pandas vs spark | NO | 70,689 shared station-days, 0 episode-label diffs, 1+0 boundary-only days |
| 5 | pandas vs spark | NO | 115,125 shared station-days, 0 episode-label diffs, 1+0 boundary-only days |
| 10 | pandas vs spark | NO | 220,964 shared station-days, 0 episode-label diffs, 1+1 boundary-only days |
