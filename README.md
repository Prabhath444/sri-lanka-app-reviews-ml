# Sri Lankan Digital Services — Customer Complaint & Sentiment Triage

An end-to-end Machine Learning application trained on **real Sri Lankan customer reviews** collected from 11 major Sri Lankan digital service apps on the Google Play Store (**MyDialog**, **Mobitel Selfcare**, **MySLT**, **ComBank Digital**, **People's Wave**, **FriMi**, **HNB Digital**, **PickMe**, **Helakuru**, **NWSDB SelfCare**, and **CEBCare**) across **English**, **Singlish**, and **Sinhala Unicode**.

## Project Files
- `01_Scrape_Sri_Lanka_App_Reviews.ipynb` — Collects, anonymizes, and exports public Sri Lankan Google Play Store reviews (`sri_lanka_app_reviews_raw.csv`).
- `02_Sri_Lanka_App_Review_ML_Training.ipynb` — Full ML workflow: data cleaning, EDA, leak-free `ColumnTransformer` preprocessing pipeline, 5-Fold Cross-Validation comparing a Decision Tree baseline against LightGBM, XGBoost, CatBoost, Extra Trees, Soft Voting Ensemble, and Stacking Ensemble, 5-Fold `GridSearchCV` tuning, evaluation (Accuracy, Weighted F1, ROC-AUC, Confusion Matrix, Feature Importance), and `.pkl` export.
- `app.py` — Interactive **Streamlit** application supporting real-time multilingual feedback triage (Single Message + Batch CSV Dashboard).
- `requirements.txt` — Python dependencies for local execution and **Streamlit Community Cloud** deployment.

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## How to Deploy Free on Streamlit Community Cloud
1. Run `01_Scrape_Sri_Lanka_App_Reviews.ipynb` in Google Colab to generate `sri_lanka_app_reviews_raw.csv`.
2. Run `02_Sri_Lanka_App_Review_ML_Training.ipynb` in Google Colab to train and download `sl_app_review_classifier.pkl`.
3. Push `app.py`, `requirements.txt`, `sl_app_review_classifier.pkl`, and both `.ipynb` notebooks to a public GitHub repository.
4. Go to [share.streamlit.io](https://share.streamlit.io), select your GitHub repository and `app.py`, and click **Deploy**.
