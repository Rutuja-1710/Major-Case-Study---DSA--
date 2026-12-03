Case Study 198 - Order Statistics in a Dynamic Dataset (Python 3.10+, matplotlib only for plot.py)
Run, in this folder:
  python3 -m unittest -v test_ost     # 15 tests
  python3 bench.py                    # about 2.5 minutes, writes results/*.csv
  python3 bench_large.py              # about 3 minutes, n up to 1,000,000
  python3 plot.py                     # writes results/fig*.png
Timings depend on the machine; see results/environment.txt for the setup used in the report.
