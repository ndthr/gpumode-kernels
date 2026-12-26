# pmpp-v3

My best submissions to the GPU MODE PMPP v3 leaderboards (`ndthrv`), top 5 only. Scores are the public leaderboard times.

| Kernel | GPU | File | Score | Rank |
|---|---|---|---|---|
| conv2d | A100 | [conv2d/a100.py](conv2d/a100.py) | 809.30 µs | #1 |
| conv2d | H100 | [conv2d/h100.py](conv2d/h100.py) | 3156.44 µs | #2 |
| grayscale | A100 | [grayscale/a100.py](grayscale/a100.py) | 2358.78 µs | #1 |
| grayscale | H100 | [grayscale/h100.py](grayscale/h100.py) | 1364.42 µs | #2 |
| matmul | A100 | [matmul/a100.py](matmul/a100.py) | 603.65 µs | #1 |
| matmul | B200 | [matmul/b200.py](matmul/b200.py) | 92.06 µs | #3 |
| matmul | H100 | [matmul/h100.py](matmul/h100.py) | 203.21 µs | #2 |
| vectoradd | A100 | [vectoradd/a100.py](vectoradd/a100.py) | 889.86 µs | #1 |
| vectoradd | H100 | [vectoradd/h100.py](vectoradd/h100.py) | 519.93 µs | #1 |

Each file is the `submission.py` behind that leaderboard entry (module docstrings removed).
