# Superseded results. Do not cite.

Everything in this folder comes from the code **before** it was changed to the
paper's design (November 2026). None of these numbers belong in the paper.

| File | What it is | Why it is superseded |
|---|---|---|
| `first_run/` | The first benchmark (MD / TeX / JSON) | The Chronos stub was in the panel, the ablations scored one 24-hour window, and there was no ACI row |
| `CUAD_Phase1_Results.pdf` | Tables from SCC job 8384526 (2026-11-01) | Old design: 70/15/15 row splits over 2021–24, a 4-model panel, origins every 23 h, one pooled q̂, last-hour weather held fixed, no Prophet row |

The paper's results are written by the current code to **`code/results/`**:

```bash
cd code
python main.py build-data && python main.py eval && python main.py report
```

`report` writes the paper's CSVs, the figures (`code/results/figures/`) and the LaTeX
numbers and tables (`code/results/paper/`). See "Paper outputs" in `code/README.md`.
