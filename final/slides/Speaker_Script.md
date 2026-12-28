# CS415 presentation

## 1. Predicting star ratings from product reviews (Efe)

We asked whether a model can learn the difference between missing a rating by one star and missing it by four. We tested two ways to teach that distinction on Amazon food reviews. I will start with the prediction task. Ege will explain how we trained the models, and Faris will show what changed.

## 2. How far off was the prediction? (Efe)

Suppose a customer gives a product one star. One model predicts two and another predicts five. Accuracy gives both predictions zero credit. In the first case the model still understands that the customer disliked the product. In the second it reverses the meaning of the review. We count an error of at least two stars as a large error.

## 3. Almost two thirds of the reviews give five stars (Efe)

We started with 568,454 reviews and removed repeated texts. That left 393,135. Every product belongs to just one split. A model that always answers five gets almost two thirds right, even though it misses every single low rating. We therefore measure macro-F1, which gives each class equal weight, together with accuracy and two measures of error distance.

## 4. What changes when we change the loss? (Ege)

We trained TextCNN with fixed word vectors and a transformer called DistilBERT. The first looks for local phrases. The second learns how words interact in context. Within each architecture we held the input data, training budget and prediction rule fixed. Cross-entropy rewards probability on the correct class. OLL charges more for probability placed further away. MLL gives equal weight to these two objectives.

## 5. Does class weighting alone reduce error? (Ege)

A simple classifier lets us check another explanation. We used TF-IDF to give distinctive words more weight and trained a logistic regression model. Giving rare ratings more weight raised macro-F1 and reduced mean absolute error, or MAE. We then tested whether weighting would also help the two neural networks.

## 6. OLL lowers average error only for TextCNN (Faris)

We used three random seeds for each loss. Compare the bars within each model because the training budgets differed. With TextCNN, OLL lowered the average error from 0.396 to 0.374 stars. With DistilBERT, it went from 0.311 to 0.313. Weighting the classes raised the average error on both networks compared with standard CE. For seed zero, we ran standard CE on an NVIDIA GPU and weighted CE on a Mac. That difference limits the comparison.

## 7. OLL reduces large errors for both models (Faris)

A large mistake means missing the correct rating by at least two stars. For TextCNN, the rate moves from 8.30% under CE to 6.81% under OLL. For DistilBERT it moves from 5.31% to 4.98%. DistilBERT made more predictions that missed by exactly one star. Those smaller mistakes still count toward MAE.

## 8. How does DistilBERT handle low ratings? (Faris)

The first pair of bars covers all reviews. Now look at what happens when we switch from CE to OLL on low ratings. For one-star reviews, the large error rate rises from 13.9% to 14.9%. For two-star reviews it moves from 9.2% to 9.8%. Class weighting had a different effect. Compared with standard CE, it reduced large errors for both low ratings on both networks, even though overall MAE rose.

## 9. Two reviews where the models disagree (Faris)

Here is a case where OLL helps. A customer complains that a gift had expired. The CE model predicts five stars, while both ordinal models get the rating right. In the second case the customer explicitly says they would buy again. Here OLL predicts one star. We chose these two examples to show both directions of error.

## 10. Do the gains survive tuning? (Faris)

We gave every loss the same number of tuning trials on TextCNN and picked the best one on the validation set. Every loss improved, and the ordinal losses kept their advantage. OLL lowered the average error by 3.8 percent and MLL by 4.2 percent. The two columns on the right change only the prediction. Instead of the most likely rating we take the median of the predicted probabilities. Plain cross-entropy then reaches 0.359, the same as MLL, without any retraining. We did not tune DistilBERT because of the training time.

## 11. Live prediction (Ege)

We will try two reviews with the same opening. The first says the coffee tastes great and the customer orders it every week. Each version of TextCNN picks the rating with the highest probability. All three predict five stars. Now we change the ending to say the bag arrived torn. CE and MLL predict three stars, while OLL predicts two. These are examples we wrote, so there is no customer rating to compare against.

## 12. Which losses meet the success criteria? (Faris)

We set our thresholds before running the experiments. We wanted at least a three percent relative drop in MAE and a five percent drop in large errors, while losing no more than one hundredth in macro-F1. TextCNN OLL and TextCNN MLL met all three targets. Both still met them after tuning. DistilBERT made fewer large errors overall with OLL, but more of them on low ratings. That is why we check each rating separately.
