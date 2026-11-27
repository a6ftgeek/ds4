# Context / agent-turn results — phase0-baseline

- **label**: phase0-baseline
- **api**: http://192.168.1.101:8000/v1/chat/completions
- **model**: deepseek-v4.1-flash
- **max_tokens**: 256
- **timeout_s**: 3600.0
- **words_per_token**: 0.798
- **started**: 2026-11-27T12:48:14-06:00
- **temperature**: 0

| case | target | prompt tok | cached tok | cached % | TTFT s | prefill tok/s | decode tok/s | wall s | note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T4 cold-32k | 32000 | 29843 | 0 | 0.0 | 223.547 | 133.50 | 21.33 | 223.9 |  |
| T5 warm repeat | 32000 | 29843 | 0 | 0.0 | 223.594 | 133.47 | 12.02 | 226.4 | identical prompt, immediately after the cold run |
| T5 warm append | 32000 | 29895 | 29877 | 99.9 | 1.078 | - | 16.00 | 1.6 | append after an exact assistant replay (reasoning included) |
| T4 cold-64k | 64000 | 59550 | 0 | 0.0 | 427.765 | 139.21 | 20.46 | 428.2 |  |
| T6 decode 64K | 64000 | 59579 | 59558 | 100.0 | 0.969 | - | 12.88 | 10.9 | warm append: cached prefix + 128 new tokens |
| T6 prefill 4K | 4000 | 3812 | 0 | 0.0 | 42.938 | 88.78 | 21.33 | 43.3 | cold prefill for the 4K decode case |
| T6 decode 4K | 4000 | 3841 | 3820 | 99.5 | 0.968 | - | 13.04 | 10.8 | warm append: cached prefix + 128 new tokens |
| T7 turn1 code | 700 | 122 | 0 | 0.0 | 2.156 | 56.59 | 8.23 | 25.5 | 6 tool schemas attached |
| T7 turn2 xslt | 1500 | 431 | 314 | 72.9 | 2.500 | 46.80 | 6.11 | 33.9 | warm prefix expected |
| T7 turn3 follow-up | 1800 | 657 | 623 | 94.8 | 1.125 | 30.22 | 8.38 | 8.8 | warm prefix expected |
