# Eksperimen_SML_Harits-Abdurrahman-Aufa

Eksperimen dan otomatisasi preprocessing dataset **Telco Customer Churn** untuk submission *Membangun Sistem Machine Learning* (Dicoding).

```
Eksperimen_SML_Harits-Abdurrahman-Aufa
├── .github/workflows/preprocessing.yml   # GitHub Actions (advance)
├── telco_churn_raw/telco_churn_raw.csv   # data mentah
└── preprocessing
    ├── Eksperimen_Harits-Abdurrahman-Aufa.ipynb
    ├── automate_Harits-Abdurrahman-Aufa.py
    └── telco_churn_preprocessing/        # train.csv, test.csv, scaler.joblib
```

Jalankan manual:

```bash
cd preprocessing
python automate_Harits-Abdurrahman-Aufa.py
```

Workflow `preprocessing.yml` berjalan setiap ada push ke data mentah / script otomatisasi, atau manual lewat tab **Actions → Run workflow**. Hasilnya diunggah sebagai artifact dan di-commit kembali ke repo.

Sumber data: IBM Telco Customer Churn (https://github.com/IBM/telco-customer-churn-on-icp4d).
