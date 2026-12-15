# Analysis of Population Growth and Future Population Trends Using Data Science

**Course:** Data Science (M23BCA503)  
**Semester:** V Semester – CSE (Artificial Intelligence)  
**Institution:** Maharaja Institute of Technology Mysore  

## Team Members
1. **Alfiya Banu**
2. **Anam Zaynah**

---

## Project Objectives
1. Collect and inspect the official projected population dataset while preserving the raw data unmodified.
2. Clean, validate, and prepare the dataset by separating the `State_Total` aggregate row from taluk/district records and investigating zero values carefully.
3. Perform descriptive statistical analysis (mean, median, variance, standard deviation, min, max, and distribution checks) across 2017–2023.
4. Conduct Exploratory Data Analysis (EDA) with histograms, box plots, scatter plots, and a correlation heatmap.
5. Engineer meaningful growth features (absolute change, percentage change, year-wise growth rate, and average annual growth) while handling zero baselines appropriately.
6. Train a regression model (with Linear Regression as a transparent baseline) using a chronological train/test split to model population trends and produce clearly labeled post-2023 model-based estimates.
7. Evaluate model performance using MAE, MSE, RMSE, and R² without fabricating metrics.
8. Summarize findings, limitations, real-world applications, and future scope.

---

## Dataset Details
- **Dataset Name:** Projected Population In Numbers (Part B)
- **Dataset Platform:** AIKosh (IndiaAI)
- **Original Dataset Source:** https://aikosh.indiaai.gov.in/web/datasets/details/projected_population_in_numbers_part_b.html
- **Raw Files:** `01_Dataset/Projected_Population_In_Numbers_b(1).csv` and `01_Dataset/raw_dataset.csv` (unmodified copy; 236 rows × 8 columns: 235 taluk/district records + 1 `State_Total` aggregate row)
- **Cleaned File:** `01_Dataset/cleaned_dataset.csv` (235 taluk/district records; `State_Total` separated)
- **Columns:** `Taluk_District`, `2017`, `2018`, `2019`, `2020`, `2021`, `2022`, `2023`
- **Note:** All figures represent projected population numbers rather than verified decennial census counts.

---

## Folder Structure
```text
Population_Growth_Analysis/
├── 01_Dataset/
│   ├── Projected_Population_In_Numbers_b(1).csv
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
│   └── correlation_heatmap.png
├── 05_Model_Results/
│   ├── evaluation_metrics.csv
│   └── model_results.txt
├── 06_Project_Report/
│   ├── Mini_Project_Report.pdf
│   └── Mini_Project_Report.docx
├── 07_Presentation/
│   └── Mini_Project_Presentation.pptx
├── README.md
└── requirements.txt
```

---

## Required Software
- Python 3.10 or higher (tested on Python 3.11.9)
- Jupyter Notebook (`jupyter` / `notebook`)
- Python packages listed in `requirements.txt`

---

## Installation Instructions
1. Open a terminal (PowerShell or Command Prompt) inside the project root folder `Population_Growth_Analysis`.
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Project & Execute All Eight Notebooks
1. Launch Jupyter Notebook from the project root folder:
   ```bash
   jupyter notebook
   ```
2. Open the `02_Jupyter_Notebooks/` folder in the Jupyter browser interface.
3. Execute the notebooks sequentially from `01` to `08`, running cells one by one (`Shift + Enter`) or using **Kernel → Restart & Run All**:
   1. `01_Problem_Definition_and_Data_Collection.ipynb`
   2. `02_Data_Preparation.ipynb`
   3. `03_Statistical_Analysis.ipynb`
   4. `04_Exploratory_Data_Analysis.ipynb`
   5. `05_Feature_Engineering_and_Selection.ipynb`
   6. `06_Machine_Learning.ipynb`
   7. `07_Model_Evaluation.ipynb`
   8. `08_Interpretation_and_Conclusion.ipynb`
