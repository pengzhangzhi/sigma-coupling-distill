| Method | Total steps | Real AL ↑ | Δ drafted/round vs CD5 [95% CI] | Expected AL ↑ | AR TV ↓ | Draft ms | Tok/s ↑ | Speedup ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original CD5 | 60k | 3.203 | — | 4.792 | 0.7828 | 6.3 | 55.6 | 1.41× |
| CD5 + IMLE-TV | 80k | 3.188 | -0.014 [-0.180, +0.160] | 4.627 | 0.7616 | 6.4 | 54.6 | 1.38× |
| CD5 + IMLE-TV | 100k | 3.230 | +0.028 [-0.159, +0.226] | 4.775 | 0.7606 | 6.5 | 54.4 | 1.38× |

A100, 100 held-out prompts × 3 paired seeds, T=1. AR 39.5 tok/s; Sigma self-spec AL 4.230, 1.38×. Real AL includes the bonus token. Expected AL / AR TV: offline, held-out on-policy rows, EMA weights, one fresh z.
