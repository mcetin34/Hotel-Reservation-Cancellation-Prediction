# Hotel Reservation Cancellation Prediction

A Streamlit demo that uses a fitted XGBoost classifier to estimate cancellation probability. Try the **3 days**, **30 days** and **180 days** buttons to change only the booking window. Then change the room price or special requests and compare the result.

## Run locally

Use Python 3.12 in a fresh virtual environment and run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python test_app.py
python -m streamlit run app.py
```

For Streamlit Community Cloud, select the main branch, app.py and Python 3.12. Keep inference.py, requirements.txt and hotel_model.joblib beside app.py. Only load trusted joblib files.

## Model inputs and interpretation

The app converts the check-in date and stay length into date fields and weekday and weekend counts. It assumes Saturday and Sunday nights are weekends. Dates are limited to 2017 and 2018 for this historical exercise. Meal plan, room type and market segment retain their numeric dataset codes because the export does not include descriptive labels.

The app applies pandas get_dummies and aligns the result to the 30 saved training columns. The displayed score uses booking_status = 1 as the cancellation class, following the positive-class prediction in the notebook. This interpretation is an assumption. The scores have not been calibrated or validated for hotel operations. Changing an input demonstrates model behavior and does not establish causality.

## Original results

The [portfolio notebook](https://github.com/mcetin34/Kaggle-20-ML-Competitions/tree/main/06_Hotel_Reservation) compared nine classifiers on a stratified 80/20 split. XGBoost achieved the highest validation ROC-AUC and was refitted on all 42,100 labeled examples.

| Metric | Original score |
|---|---:|
| Validation ROC-AUC | 0.896656 |
| Validation accuracy | 0.821734 |
| Validation F1 | 0.770805 |
| Kaggle public ROC-AUC | 0.90596 |
| Kaggle private ROC-AUC | 0.89921 |

The app tests verify feature encoding and inference. They do not repeat training or evaluation.

## Optional training

Download train.csv and test.csv from [Kaggle S3E7](https://www.kaggle.com/competitions/playground-series-s3e7/data) under the [competition rules](https://www.kaggle.com/competitions/playground-series-s3e7/rules). Place both files next to the notebook and install Jupyter, matplotlib and seaborn in addition to the app requirements. Run the notebook in order. Back up hotel_model.joblib first because the export cell overwrites it and checks the reloaded predictions. The MIT license covers original code and documentation only.
