# Smart Agriculture Yield Prediction

This project predicts agricultural crop yields in India using Machine Learning models (**Gradient Boosting** and **XGBoost**), deployed via an interactive, premium **Streamlit** web application.

## 🚀 Setup Instructions

### 1. Requirements

First, install the Python requirements:

```bash
pip install -r requirements.txt
```

### 2. Prepare Data and Train Models

We use historical agricultural data. If you have downloaded a dataset from Kaggle (such as "Crop Yield Data India"), place it inside the `data/` folder and name it `crop_yield.csv`.

If you **do not** have a dataset ready, do not worry! Our script will automatically generate a mock synthetic India crop yield dataset for immediate testing.

```bash
python src/train.py
```

This will preprocess the data, train both the Gradient Boosting Regressor and the XGBRegressor, and save the pipelines as `.pkl` files inside the `models/` directory.

### 3. Launch the Application

Once the models are saved, start the Streamlit web server:

```bash
streamlit run app.py
```

It will automatically launch a beautifully styled dashboard in your web browser where you can input conditions like rainfall, temperature, crop type, and fertilizer metrics to instantly fetch predicted crop yields.
