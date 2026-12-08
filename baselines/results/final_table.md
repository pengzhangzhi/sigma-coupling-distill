Shared loop (Sigma's loop, bonus encoded separately) unless noted; 300 (prompt, seed) pairs; GPU ['NVIDIA A100-SXM4-80GB']; AR 39.2 tok/s (EAGLE-3 job: 39.6).

| Method | Trainable params | Train GPU-h | Real AL ↑ (mean ± sd over 3 seeds) | Drafts / round | Draft ms ↓ | Round ms ↓ | Tok/s ↑ | Speedup ↑ [95% CI] | Native loop: AL / round ms / speedup |
|---|---|---|---|---|---|---|---|---|---|
| AR | — | — | 1.00 | — | — | 25.5 | 39.2 | 1.00× | — |
| EAGLE-3 (chain, 7 drafts) | 182M | 18.4 (A100) | 3.22 ± 0.23 | 7 | 14.7 | 66.5 | 48.4 | 1.22× [1.18, 1.28] | 3.21 / 41.3 / 1.96× |
| DFlash | 629M | 8.2 (A100) | 2.51 ± 0.06 | 32 | 7.2 | 59.3 | 42.3 | 1.08× [1.02, 1.15] | 2.50 / 33.7 / 1.89× |
| DFlash2 | 721M | 9.8 (A100) | 2.48 ± 0.13 | 32 | 12.9 | 65.5 | 37.9 | 0.97× [0.92, 1.02] | 2.63 / 40.0 / 1.68× |
| DSpark | 696M | 3.8 (H200) | 2.79 ± 0.05 | 32 | 15.1 | 67.7 | 41.3 | 1.05× [1.00, 1.11] | 2.69 / 42.2 / 1.63× |
| FlashMap (1-step) | 483M | 9.4 (H200) | 1.82 ± 0.05 | 32 | 18.4 | 70.6 | 25.8 | 0.66× [0.62, 0.70] | 1.90 / 45.0 / 1.08× |
| FlashMap (2-step) | 483M | 9.4 (H200) | 1.86 ± 0.03 | 32 | 30.7 | 82.8 | 22.5 | 0.57× [0.54, 0.62] | 1.87 / 57.3 / 0.83× |
| Sigma self-speculation | — | — | 4.23 ± 0.14 | 32 | 26.6 | 78.5 | 53.9 | 1.38× [1.29, 1.48] | — |
| Ours (CD5) | 582M | 5.2 (H200) | 3.20 ± 0.07 | 32 | 6.5 | 58.4 | 54.9 | 1.40× [1.34, 1.47] | — |

Extra rows:

| Method | Trainable params | Train GPU-h | Real AL ↑ (mean ± sd over 3 seeds) | Drafts / round | Draft ms ↓ | Round ms ↓ | Tok/s ↑ | Speedup ↑ [95% CI] | Native loop: AL / round ms / speedup |
|---|---|---|---|---|---|---|---|---|---|
| DFlash objective on CD5's architecture (earlier run) | — | — | 2.44 ± 0.06 | 32 | 6.1 | 58.1 | 42.0 | 1.07× [1.03, 1.13] | 2.49 / 32.5 / 1.95× |
| FlashMap 1-step, ckpt chosen on validation (distill 12k) | 483M | 9.4 (H200) | 2.33 ± 0.06 | 32 | 18.5 | 70.6 | 33.1 | 0.84× [0.80, 0.89] | 2.34 / 45.1 / 1.33× |
| FlashMap 2-step, ckpt chosen on validation (distill 12k) | 483M | 9.4 (H200) | 2.24 ± 0.10 | 32 | 30.7 | 82.9 | 27.0 | 0.69× [0.65, 0.73] | — |
| FlashMap flow teacher, 1 Euler step (no distillation) | — | — | 2.34 ± 0.09 | 32 | 18.2 | 70.3 | 33.3 | 0.85× [0.81, 0.90] | — |
