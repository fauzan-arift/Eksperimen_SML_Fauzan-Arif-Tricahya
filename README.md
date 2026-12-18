# Eksperimen SML - Fauzan Arif Tricahya

Data exploration and preprocessing for the Dicoding **Membangun Sistem Machine Learning** submission.

## Dataset
[Diabetes Dataset](https://www.kaggle.com/datasets/aravindpcoder/diabetes-dataset), with lab records from Medical City Hospital and Al-Kindy Teaching Hospital, Iraq.
- 1000 rows, 14 columns
- Target `CLASS`: N (non-diabetic), P (prediabetic), Y (diabetic)

## Structure
```
├── diabetes_raw/
│   └── diabetes.csv
└── preprocessing/
    ├── Eksperimen_Fauzan-Arif-Tricahya.ipynb
    ├── automate_Fauzan-Arif-Tricahya.py
    └── diabetes_preprocessing/
        ├── train_preprocessed.csv
        └── test_preprocessed.csv
```

## Steps
1. Data loading and EDA (class distribution, outliers, correlation)
2. Preprocessing:
   - clean `CLASS` and `Gender` labels
   - drop ID columns and duplicates
   - encoding
   - stratified 80:20 split
   - IQR capping
   - scaling
3. Save the output to `preprocessing/diabetes_preprocessing/`

## Run
Notebook:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook preprocessing/Eksperimen_Fauzan-Arif-Tricahya.ipynb
```

Automated preprocessing (same steps as the notebook):
```bash
python preprocessing/automate_Fauzan-Arif-Tricahya.py
```
