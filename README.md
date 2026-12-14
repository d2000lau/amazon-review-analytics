# amazon review analytics pipeline

i built this project to explore how amazon product reviews can be processed and analysed through a complete data pipeline, from raw data ingestion to forecasting, machine learning and dashboard visualisation

the project processes 50,000 amazon beauty reviews, resulting in 49,872 reviews after cleaning

## tech stack

python, apache spark, postgresql, dbt, apache airflow, docker compose, pandas, scikit learn, statsmodels, jupyterlab and metabase

![dashboard overview](docs/dashboard_overview.png)

## architecture

```text
amazon reviews 2023 (all_beauty)
    ↓
raw data preparation (jsonl to csv)
    ↓
bronze layer (raw csv)
    ↓
spark (cleaning and transformation)
    ↓
silver layer (parquet)
    ↓
postgresql
    ↓
dbt (data modelling and testing)
    ↓
forecasting and machine learning
    ↓
metabase dashboard
```

the entire pipeline is orchestrated through a single airflow dag

```text
ingest_raw_reviews
    ↓
transform_reviews_with_spark
    ↓
load_silver_to_postgres
    ↓
dbt_run
    ↓
dbt_test
    ↓
forecast_review_volume / train_negative_review_model
```

## what i wanted to find out

which products and brands receive the best and worst ratings?

how does customer sentiment change over time?

how many reviews can we expect over the next three months?

can negative reviews be identified using only the review text?

## running the project locally

docker desktop is required with at least 6 gb of allocated memory

```bash
cp .env.example .env
```

set `POSTGRES_PASSWORD` and `AIRFLOW_UID` in the `.env` file and download the dataset into `data/raw_external`

```bash
docker compose build
docker compose up airflow-init
docker compose up -d
docker compose run --rm airflow-webserver python ingestion/prepare_amazon_dataset.py
```

airflow: http://localhost:8080

default airflow login: admin / admin

metabase: http://localhost:3000

jupyterlab: http://localhost:8888

to find the jupyterlab access token:

```bash
docker compose logs jupyter
```

open airflow and trigger `amazon_reviews_pipeline`

to run the unit tests:

```bash
docker compose run --rm airflow-webserver python -m pytest tests
```

## data quality

i used spark to remove duplicate reviews, empty review texts, invalid ratings and missing dates

dbt tests are used to check unique keys, missing values in required keys, valid rating values, product relationships and duplicate months

one issue with the source data is that some products have missing category information, so i used brands for product comparisons instead

## exploratory data analysis

after cleaning the dataset, i ended up with 49,872 reviews

the average rating was 4.07 out of 5, with 74.09% positive reviews, 16.71% negative reviews and 9.21% neutral reviews

i also explored whether verified purchases receive different ratings compared to non verified purchases and whether review length is related to the star rating

the full analysis can be found in the [exploratory analysis notebook](notebooks/01_exploratory_analysis.ipynb)

![rating distribution](docs/figures/01_rating_distribution.png)

![monthly volume and rating](docs/figures/02_monthly_volume_and_rating.png)

## forecasting

i used historical monthly review counts to forecast the review volume for the next three months

the forecasting method depends on how much historical data is available

24 months or more: holt winters with additive trend and yearly seasonality

6 to 23 months: holt linear trend

less than 6 months: historical average

for this dataset, the selected method was holt winters with additive trend and seasonality

the model achieved a validation wape of 20.52% on held out historical months

a lower wape indicates a smaller forecasting error, but this result is based on historical data and does not guarantee future accuracy

the forecast results are stored in `analytics.forecast_review_volume`

## negative review classifier

i wanted to see whether negative reviews could be identified from their text without relying on the star rating as an input

i combined the review summary and review body and converted the text into tf idf features using unigrams and bigrams

reviews with 1 or 2 stars were labelled as negative

i compared naive bayes and logistic regression against a majority class baseline, with logistic regression using c = 10 achieving the best validation f1 score

the selected model was evaluated on a separate test set of 9,975 reviews

**test results**

accuracy: 92.67%

precision: 74.97%

recall: 84.28%

f1 score: 0.7936

95% confidence interval for f1: 0.7798 to 0.8077

pr auc: 0.8607

roc auc: 0.9662

the majority class baseline achieved an accuracy of 83.29% but had an f1 score of 0 and a pr auc of 0.1671

although the baseline had relatively high accuracy, it failed to identify any negative reviews

the logistic regression model identified around 84 out of every 100 actual negative reviews, which could help customer support teams prioritise reviews that need attention

the model is automatically retrained through airflow after the dbt tests pass

![model evaluation](docs/figures/06_confusion_roc_pr.png)

more details can be found in the [model evaluation notebook](notebooks/02_model_evaluation.ipynb) and the [model card](docs/model_card.md)

## dashboard

i used metabase to bring the analytics and machine learning results together in one dashboard

the dashboard covers overall review statistics, historical trends, customer sentiment, product and brand performance, review volume forecasting and negative review predictions

![predictive analytics dashboard](docs/dashboard_ml.png)

## limitations

the dataset only contains the first 50,000 reviews from the beauty category and is not a random sample of all amazon reviews

star ratings do not always reflect the sentiment expressed in the review text, which introduces some noise into the classification labels

the classifier uses a random data split rather than a chronological split, so its performance on future reviews may be different

the local environment also uses a single postgresql instance for both airflow metadata and analytics, which i would separate in a production environment

## moving the project to azure

the project currently runs locally using docker compose, but i also considered how the architecture could be adapted for a cloud production environment

**data storage**

azure data lake storage gen2 for the bronze and silver layers

**data processing**

azure databricks for spark transformations

**database**

azure database for postgresql for storing analytics tables

**orchestration**

azure container apps or managed airflow for running the pipeline

**data modelling**

dbt core running in a container or dbt cloud

**machine learning**

azure machine learning for model registration and scheduled retraining

**visualisation**

power bi service for reporting and dashboards

this is a proposed cloud architecture rather than an implemented azure deployment

## repository structure

```text
airflow/dags/   pipeline orchestration
ingestion/      dataset preparation and raw ingestion
spark/          data cleaning and transformation
loading/        loading parquet data into postgresql
dbt/            data models and quality tests
forecasting/    monthly review volume forecasting
ml/             classifier training and data access
notebooks/      exploratory analysis and model evaluation
reports/        model performance metrics
tests/          unit tests
docs/           figures, dashboards and model card
```