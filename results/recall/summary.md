| Question | recall (whole history, one request) | agent's own view after compaction | small-context rival (64K per call) |
|---|---|---|---|
| Q1 (audit fact) | 3/3 | 0/3 | 3/3 |
| Q2 (audit fact) | 3/3 | 0/3 | 3/3 |
| Q3 (audit fact) | 3/3 | 0/3 | 3/3 |
| Q4 (exact detail) | 3/3 | 0/3 | 1/3 |
| Q5 (exact detail) | 1/3 | 0/3 | 2/3 |
| Q6 (exact detail) | 2/3 | 0/3 | 2/3 |
| Q7 (exact detail) | 2/3 | 0/3 | 3/3 |
| Q8 (exact detail) | 3/3 | 0/3 | 0/3 |
| Q9 (exact detail) | 0/3 | 0/3 | 1/3 |
| Q10 (exact detail) | 1/3 | 0/3 | 2/3 |

R: passed 21 of 30 completed runs; questions solved (2 of 3 runs) 7 of 10; abstained 0; timeouts 0, errors 0; 30 calls, 11,966,124 input tokens, 1132.9 s.
V: passed 0 of 30 completed runs; questions solved (2 of 3 runs) 0 of 10; abstained 30; timeouts 0, errors 0; 30 calls, 4,858,734 input tokens, 168.7 s.
C: passed 20 of 30 completed runs; questions solved (2 of 3 runs) 7 of 10; abstained 1; timeouts 0, errors 0; 90 calls, 763,890 input tokens, 1172.9 s.
Recall quote check: 13 verified, 0 flagged, 14 unsupported, 3 abstained; 9 runs were both correct and fully quote-verified.
Post-hoc reading (not the frozen rule; for exact-detail questions the expected number is the trailing empty line the Read tool prints, so N-1 is also accepted): R 29 of 30, V 0 of 30, C 27 of 30 completed runs.
