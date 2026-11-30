# MediBuddy Insurance Analytics

A data analysis and machine learning project exploring insurance policy charges, with a model that estimates charges from policyholder characteristics.

## Project contents

- [Analysis notebook](notebooks/MediBuddy_Insurance_Analysis.ipynb)
- [PDF project report](reports/MediBuddy_Project_Report.pdf)
- [Python source code](src/)
- [Charts](outputs/figures/)
- [Result tables](outputs/tables/)
- [Saved model](outputs/models/best_model.joblib)
- [Requirements](requirements.txt)

## Data privacy

The source insurance spreadsheets and the processed policy-level dataset are private and are not included in this public repository. Do not upload them here.

To run the analysis, place the two authorized source spreadsheets on your own computer at:

- `data/raw/Medibuddy_Insurance_Data_Price_1_2.xlsx`
- `data/raw/Medibuddy_insurance_data_personal_details_1_2.xlsx`

The preparation step creates `data/processed/medibuddy_merged.csv` locally. The `data/` folder is ignored by Git, so these files will not be included in future commits. If you do not have permission to use the source data, do not run the data pipeline.

## Project layout

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── 01_prepare_data.py
│   ├── 02_analysis.py
│   ├── 03_model.py
│   ├── 04_build_report.py
│   ├── medibuddy_features.py
│   ├── predict_example.py
│   └── run_all.py
├── notebooks/
│   └── MediBuddy_Insurance_Analysis.ipynb
├── outputs/
│   ├── figures/       # PNG charts
│   ├── tables/        # CSV result tables
│   ├── models/        # saved model
│   ├── key_findings.json
│   └── model_results.json
└── reports/
    └── MediBuddy_Project_Report.pdf
```

## Run the project

You need Python 3.10 or newer and the private input spreadsheets described above.

1. Open a terminal in the project folder.
2. Install the packages: `pip install -r requirements.txt`
3. Run the full pipeline: `python src/run_all.py`
4. Optionally rebuild the PDF report: `python src/04_build_report.py`
5. Try the saved model: `python src/predict_example.py`
6. Open the notebook: `jupyter notebook notebooks/MediBuddy_Insurance_Analysis.ipynb`

The notebook, report, charts, tables, model, and JSON summaries already in this repository are analysis outputs. Rerunning the pipeline will replace them.

## Analysis summary

The analysis covers eight questions about age, gender, region, dependents, BMI, smoking and policy charges. In this dataset, smoking status, BMI and age were the strongest signals associated with charges. The selected Ridge model achieved a test-set R² of about 0.886. These results describe associations in the available data and should not be read as causal claims.

See the [notebook](notebooks/MediBuddy_Insurance_Analysis.ipynb) for the analysis and the [full report](reports/MediBuddy_Project_Report.pdf) for charts, methodology and limitations.

## Project video

[Watch the video submission on Google Drive](https://drive.google.com/file/d/1exKiEqDRnrnNjiTKUVrgVOZ2-KtA1flx/view?usp=sharing).
