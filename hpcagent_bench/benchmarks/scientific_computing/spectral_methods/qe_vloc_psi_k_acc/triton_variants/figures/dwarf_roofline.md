Roofline: RTX 5060 Ti, fp64 peak 370 Gflop/s, DRAM 448 GB/s (G = 10^9)

| label | group | ms (median) | time from | Gflop | GB | flop/B | Gflop/s | GB/s | % of roof |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| vloc M | vloc | 0.868 | CSV | 0.08 | 0.06 | 1.2273 | 90.99 | 74.1 | 25% |
| vloc L | vloc | 39.052 | CSV | 5.74 | 4.34 | 1.3216 | 146.93 | 111.2 | 40% |
| vexx_k M | vexx_k | 30.657 | CSV | 5.61 | 7.65 | 0.7326 | 182.87 | 249.6 | 56% |
| vexx_k L | vexx_k | 1373.730 | CSV | 110.73 | 279.34 | 0.3964 | 80.61 | 203.3 | 45% |
| vexx_k XL | vexx_k | 685.310 | CSV | 127.39 | 165.53 | 0.7696 | 185.89 | 241.5 | 54% |
