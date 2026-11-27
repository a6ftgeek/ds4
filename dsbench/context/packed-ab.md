# Context / agent-turn results — phase1-packed

- **label**: phase1-packed
- **api**: http://192.168.1.101:8000/v1/chat/completions
- **model**: deepseek-v4.1-flash
- **max_tokens**: 256
- **timeout_s**: 3600.0
- **words_per_token**: 0.798
- **started**: 2026-11-27T14:04:09-06:00
- **temperature**: 0

| case | target | prompt tok | cached tok | cached % | TTFT s | prefill tok/s | decode tok/s | wall s | note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T4 cold-32k | 32000 | 29843 | 0 | 0.0 | 252.000 | 118.42 | 20.51 | 252.4 |  |
| T5 warm repeat | 32000 | 29843 | 0 | 0.0 | 251.985 | 118.43 | 14.32 | 254.4 | identical prompt, immediately after the cold run |
| T5 warm append | 32000 | 29895 | 29877 | 99.9 | 1.062 | - | 18.27 | 1.5 | append after an exact assistant replay (reasoning included) |
| T4 cold-64k | 64000 | 59550 | 0 | 0.0 | 508.610 | 117.08 | 20.51 | 509.0 |  |
| T6 decode 64K | 64000 | 59579 | 59558 | 100.0 | 0.907 | - | 10.49 | 13.1 | warm append: cached prefix + 128 new tokens |
| T6 prefill 4K | 4000 | 3812 | 0 | 0.0 | 42.875 | 88.91 | 21.33 | 43.2 | cold prefill for the 4K decode case |
| T6 decode 4K | 4000 | 3841 | 3820 | 99.5 | 1.468 | - | 12.41 | 11.8 | warm append: cached prefix + 128 new tokens |
| T7 turn1 code | 700 | 122 | 0 | 0.0 | 2.094 | 58.26 | 9.18 | 23.0 | 6 tool schemas attached |
| T7 turn2 xslt | 1500 | 431 | 314 | 72.9 | 2.594 | 45.10 | 6.29 | 33.1 | warm prefix expected |
| T7 turn3 follow-up | 1800 | 657 | 623 | 94.8 | 1.297 | 26.21 | 8.59 | 8.8 | warm prefix expected |
