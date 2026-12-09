
### injected clump, sigma = 0.05 GeV

| model | params | s/epoch | f=0.05 | f=0.2 | gate |
|---|---|---|---|---|---|
| pair-count GBDT |  |  | 0.961 ± 0.005 | 0.999 ± 0.000 |  |
| V0 | 105304 | 12.6 | 0.546 ± 0.011 | 0.822 ± 0.018 | fail |
| V1 | 106336 | 12.6 | 0.543 ± 0.007 | 0.788 ± 0.019 | fail |
| V2 | 107044 | 47.7 | 0.743 ± 0.015 | 0.946 ± 0.008 | fail |
| V3 | 107044 | 19.3 | 0.857 ± 0.020 | 0.940 ± 0.010 | fail |
| V5 | 106916 | 51.3 | 0.731 ± 0.008 | 0.987 ± 0.004 | fail |

rows = 500 Maxwell samples from 100 initial states, 5 test folds x seeds ['1']; gate: variant AUC(f=0.05) >= GBDT AUC - 0.03 at sigma = 0.05.
