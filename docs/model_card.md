# negative review classifier

## purpose

the idea behind this model is to identify negative amazon reviews based on their text so customer support teams can prioritise reviews that may need attention

the model is intended to assist human review rather than make automated decisions about customers or sellers

## data and training

i used the first 50000 reviews from the amazon reviews 2023 all_beauty dataset, which lead in 49872 reviews after processing

reviews with 1 or 2 stars were labelled as negative, making up 16.71% of the dataset

i combined the review summary and review body and used tf idf with unigrams and bigrams to represent the text

i compared naive bayes and logistic regression with a majority class baseline, logistic regression with c = 10 performed best on the validation set

the data was split into 60% training, 20% validation and 20% testing

## results

the selected model achieved an accuracy of 92.67% and an f1 score of 0.7936 on 9,975 unseen test reviews, with a 95% confidence interval between 0.7798 and 0.8077 for the f1 score

at a classification threshold of 0.5, the model correctly identified 84.28% of negative reviews, while 74.97% of the reviews it flagged were actually negative

the pr auc was 0.8607 compared to 0.1671 for the majority class baseline, which had an f1 score of 0 because it never predicted a negative review

## limitations

the model can struggle with short reviews, sarcasm, mixed sentiment and reviews where the text does not match the star rating

the dataset only covers beauty products and is not randomly sampled, so the results may not generalise to other product categories

the data was split randomly rather than chronologically, meaning the results do not necessarily reflect future performance

## retraining

the model is retrained through airflow whenever the pipeline runs successfully and the dbt tests pass