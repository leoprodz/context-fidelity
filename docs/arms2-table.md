## Passes over repeats

| arm | p6 | p8r | q2_distinct_reads | q3_routes_total |
|---|---|---|---|---|
| Rolling summary 64K | 2/3 | 1/3 | 1/3 | 1/3 |
| Hybrid retrieval 64K | 0/3 | 0/3 | 3/3 | 3/3 |
| Hybrid retrieval 128K | not run | not run | not run | not run |

## Detail

| arm | question | passes | wrong | empty | error | answers | prompt tokens/call (median) | calls | seconds (median answer; chain total) |
|---|---|---|---|---|---|---|---|---|---|
| Rolling summary 64K | p6 | 2/3 | 0 | 0 | 1 | 1830, 1830, error (expect 1830) | 60,392 | 7/7/3 summary steps + 1 answer | 8; chain 448 |
| Rolling summary 64K | p8r | 1/3 | 2 | 0 | 0 | 13019, 12994, 13,539 (expect 13539) | 60,473 | 7/7/7 summary steps + 1 answer | 22; chain 549 |
| Rolling summary 64K | q2_distinct_reads | 1/3 | 0 | 0 | 2 | 548 distinct paths., error, error (expect 548) | 78,801 | 8/6/6 summary steps + 1 answer | 53; chain 767 |
| Rolling summary 64K | q3_routes_total | 1/3 | 0 | 0 | 2 | 475 route decorators, error, error (expect 475) | 78,798 | 8/6/6 summary steps + 1 answer | 9; chain 767 |
| Hybrid retrieval 64K | p6 | 0/3 | 3 | 0 | 0 | 819, 866, 819 (expect 1830) | 63,670 | 1 | 46 |
| Hybrid retrieval 64K | p8r | 0/3 | 3 | 0 | 0 | Exact total: 11577, 11,577, 11577 (expect 13539) | 64,240 | 1 | 24 |
| Hybrid retrieval 64K | q2_distinct_reads | 3/3 | 0 | 0 | 0 | 548 distinct file pa, 548 distinct paths (, 0125 (expect 548) | 60,414 | 1 | 37 |
| Hybrid retrieval 64K | q3_routes_total | 3/3 | 0 | 0 | 0 | 475, 475, 475 (expect 475) | 61,982 | 1 | 129 |

## Rolling summary chain steps (tokens per step, API counts)

| history | repeat | step | prompt tokens | completion tokens | finish | seconds |
|---|---|---|---|---|---|---|
| p6 | 1 | 1 | 48255 | 5735 | stop | 43.77 |
| p6 | 1 | 2 | 48796 | 5898 | stop | 238.46 |
| p6 | 1 | 3 | 49978 | 6044 | stop | 29.26 |
| p6 | 1 | 4 | 50346 | 5583 | stop | 38.75 |
| p6 | 1 | 5 | 50347 | 5710 | stop | 140.4 |
| p6 | 1 | 6 | 59748 | 5117 | stop | 96.94 |
| p6 | 1 | 7 | 54120 | 4483 | stop | 70.44 |
| p6 | 2 | 1 | 48255 | 4401 | stop | 46.31 |
| p6 | 2 | 2 | 48736 | 4419 | stop | 88.14 |
| p6 | 2 | 3 | 49990 | 3506 | stop | 32.68 |
| p6 | 2 | 4 | 50143 | 5714 | stop | 73.39 |
| p6 | 2 | 5 | 50113 | 5238 | stop | 101.32 |
| p6 | 2 | 6 | 59836 | 8830 | stop | 53.3 |
| p6 | 2 | 7 | 52132 | 7274 | stop | 52.71 |
| p6 | 3 | 1 | 48255 | 3347 | stop | 152.56 |
| p6 | 3 | 2 | 48841 | 7337 | stop | 40.16 |
| p6 | 3 | 3 | 49873 | 10876 | stop | 60.31 |
| p8r | 1 | 1 | 48255 | 2358 | stop | 34.97 |
| p8r | 1 | 2 | 48753 | 5763 | stop | 74.02 |
| p8r | 1 | 3 | 49958 | 5035 | stop | 35.75 |
| p8r | 1 | 4 | 50195 | 3951 | stop | 22.26 |
| p8r | 1 | 5 | 50160 | 3125 | stop | 69.65 |
| p8r | 1 | 6 | 59869 | 3440 | stop | 21.52 |
| p8r | 1 | 7 | 51731 | 4367 | stop | 30.72 |
| p8r | 2 | 1 | 48255 | 6067 | stop | 82.06 |
| p8r | 2 | 2 | 48653 | 8007 | stop | 92.06 |
| p8r | 2 | 3 | 49759 | 7724 | stop | 48.3 |
| p8r | 2 | 4 | 50297 | 5735 | stop | 133.69 |
| p8r | 2 | 5 | 50222 | 3647 | stop | 19.2 |
| p8r | 2 | 6 | 59299 | 6120 | stop | 154.1 |
| p8r | 2 | 7 | 55589 | 10801 | stop | 81.93 |
| p8r | 3 | 1 | 48255 | 7453 | stop | 173.96 |
| p8r | 3 | 2 | 48714 | 5001 | stop | 38.53 |
| p8r | 3 | 3 | 49883 | 6584 | stop | 136.36 |
| p8r | 3 | 4 | 50376 | 4451 | stop | 103.19 |
| p8r | 3 | 5 | 50341 | 2742 | stop | 31.54 |
| p8r | 3 | 6 | 59324 | 8266 | stop | 36.77 |
| p8r | 3 | 7 | 56496 | 6726 | stop | 28.54 |
| real | 1 | 1 | 45080 | 5351 | stop | 72.76 |
| real | 1 | 2 | 43641 | 6026 | stop | 68.42 |
| real | 1 | 3 | 45048 | 10111 | stop | 51.27 |
| real | 1 | 4 | 44888 | 2716 | stop | 59.04 |
| real | 1 | 5 | 43125 | 2598 | stop | 17.02 |
| real | 1 | 6 | 45856 | 13971 | stop | 185.5 |
| real | 1 | 7 | 55180 | 9588 | stop | 223.37 |
| real | 1 | 8 | 10749 | 5818 | stop | 173.54 |
| real | 2 | 1 | 45080 | 8456 | stop | 98.27 |
| real | 2 | 2 | 43594 | 4345 | stop | 97.86 |
| real | 2 | 3 | 45031 | 6492 | stop | 168.88 |
| real | 2 | 4 | 44986 | 8682 | stop | 65.82 |
| real | 2 | 5 | 43280 | 3435 | stop | 63.87 |
| real | 2 | 6 | 45277 | 7943 | stop | 129.33 |
| real | 3 | 1 | 45080 | 11746 | stop | 63.57 |
| real | 3 | 2 | 43626 | 6559 | stop | 145.38 |
| real | 3 | 3 | 45066 | 7925 | stop | 207.69 |
| real | 3 | 4 | 44939 | 7724 | stop | 141.67 |
| real | 3 | 5 | 43133 | 2907 | stop | 13.56 |
| real | 3 | 6 | 45216 | 8753 | stop | 194.72 |
