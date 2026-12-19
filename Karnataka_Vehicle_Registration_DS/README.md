# Analysis and Visualization of Monthly Vehicle Registration Trends in Karnataka Using Data Science

**Course:** Data Science (M23BCA503) | V Semester – CSE (Artificial Intelligence) | AY 2026–2027  
**Domain:** Transport  
**Student:** Yashwanth CS (4MH24CA062)

---

## Problem Statement
To investigate the growth of monthly vehicle registrations in Karnataka (January 2014 – October 2026), compare vehicle classes, fuel types, and emission norm transitions, analyze seasonality and the COVID-19 lockdown impact, and forecast future monthly registrations.

## Dataset Description & Source
- **Dataset Name:** Vehicle Class and Fuel Norms-wise Total Number of Vehicles Registered in each month for Karnataka
- **Original Source:** Tathyakosh / Dataful — https://www.tathyakosh.in/datasets/dataful-18296
- **Coverage:** Jan 2014 – Oct 2026 (154 months, 4,748 rows)
- **Raw Columns:** `date`, `year`, `month`, `state_name`, `vehicle_class`, `fuel`, `norms`, `registrations`
- **Cleaned Columns:** Adds `month_num`, `quarter`, `vehicle_category`, `fuel_group`

## Project Directory Structure
```text
Karnataka_Vehicle_Registration_DS/
├── 01_Dataset/
│   ├── raw_dataset.csv
│   ├── cleaned_dataset.csv
│   └── dataset_source.txt
├── 02_Jupyter_Notebooks/
│   ├── 01_Problem_Definition_and_Data_Collection.ipynb
│   ├── 02_Data_Preparation.ipynb
│   ├── 03_Statistical_Analysis.ipynb
│   ├── 04_Exploratory_Data_Analysis.ipynb
│   ├── 05_Feature_Engineering_and_Selection.ipynb
│   ├── 06_Machine_Learning.ipynb
│   ├── 07_Model_Evaluation.ipynb
│   └── 08_Interpretation_and_Conclusion.ipynb
├── 03_Source_Code/
│   ├── data_preprocessing.py
│   ├── visualization.py
│   └── model_training.py
├── 04_Visualizations/
│   ├── histograms.png
│   ├── boxplots.png
│   ├── scatterplots.png
│   ├── correlation_heatmap.png
│   └── (additional EDA & forecast plots)
├── 05_Model_Results/
│   ├── evaluation_metrics.csv
│   └── model_results.txt
├── 06_Project_Report/
├── 07_Presentation/
├── README.md
└── requirements.txt
```

## How to Run
1. Open a terminal inside `Karnataka_Vehicle_Registration_DS/`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
4. Open the notebooks in `02_Jupyter_Notebooks/` in sequential order (`01` through `08`) and run all cells.
