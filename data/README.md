# Dataset Information & License

- **Dataset:** Student Performance (UCI Machine Learning Repository #320)
- **URL:** https://archive.ics.uci.edu/dataset/320/student+performance
- **Author:** Paulo Cortez (2008), University of Minho, Portugal
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Frozen File:** `data/raw/student_performance.csv` (~1,044 rows combining Math & Portuguese)

## How to Download & Freeze
Run once from the project root:

```bash
python scripts/download_data.py
```

This downloads the official UCI archive, combines `student-mat.csv` (395 rows) and `student-por.csv` (649 rows), and saves a single frozen CSV at `data/raw/student_performance.csv`.
