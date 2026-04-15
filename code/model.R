library(tidyverse)
library(caret)
library(keras3)
library(tensorflow)
library(reticulate)
library(glmnet)
library(nnet)
library(corrplot)
library(ggcorrplot)
library(ModelMetrics)
library(modelsummary)
library(stargazer)
library(ggplot2)
library(plotrix)
library(HDCI)
library(psych)

# This R file does the following things:
#   1. divide the whole dataset into train and test datasets
#   2. fit LASSO model on valence and arousal and assign them into different
#      emotion classes
#   3. fit a multinomial model for directly classifying emotions
#   4. fit a multinomial model for classifying quandrants
#   5. fit a two-staged multinomial model for classifying emotions




# data
set.seed(123)
temp <- read.csv("../data/MEC.csv")
emo <- temp %>%
  count(Emotion)
temp <- temp %>%
  select(-c(X))
unique(temp$Emotion)

train_i <- sample(1:nrow(temp), size=0.8*nrow(temp))
train <- temp[train_i, ]
test <- temp[-train_i, ]


########## lasso
X <- train %>% 
  select(-c(valence_mean, arousal_mean, valence_std, arousal_std,
            Radius, Emotion, Angle))
X <- as.matrix(X)
Y_arousal <- as.matrix(train$valence_mean)
Y_valence <- as.matrix(train$arousal_mean)

test_X <- test %>%
  select(-c(valence_mean, arousal_mean, valence_std, arousal_std,
            Radius, Emotion, Angle))
test_X <- as.matrix(test_X)
test_Y_a <- as.matrix(test$arousal_mean)
test_Y_v <- as.matrix(test$valence_mean)

model_a <- glmnet(X, Y_arousal, alpha=1)
cv_lasso_a <- cv.glmnet(X, Y_arousal, alpha=1)
lambda_a <- cv_lasso_a$lambda.min
lasso_a <- glmnet(X, Y_arousal, newx=test_X, lambda=lambda_a)

model_v <- glmnet(X, Y_valence, alpha=1)
cv_lasso_v <- cv.glmnet(X, Y_valence, alpha=1)
lambda_v <- cv_lasso_v$lambda.min
lasso_v <- glmnet(X, Y_valence, alpha=1, lambda=lambda_v)

v_pred <- predict(lasso_v, newx=test_X, s="lambda.min")
a_pred <- predict(lasso_a, newx=test_X, s="lambda.min")
emo_test <- test[,"Emotion"]
Angle <- atan2(a_pred, v_pred) *180/pi
Angle[Angle < 0] <- Angle[Angle < 0] + 360

coef_min <- as.matrix(coef(cv_lasso_a))
coef_df <- data.frame(
  Variable=rownames(coef_min),
  Coefficient = coef_min[,1]
)
coef_df <- coef_df[coef_df$Coefficient != 0, ]

coef_df# stargazer(coef_df, summary=FALSE, rownames=FALSE)



# predict quadrant
q_test <- as.factor(case_when(
  test$valence_mean >= 0 & test$arousal_mean >= 0 ~ 1,
  test$valence_mean >= 0 & test$arousal_mean < 0 ~ 4,
  test$valence_mean < 0 & test$arousal_mean >= 0 ~ 2,
  test$valence_mean < 0 & test$arousal_mean < 0 ~ 3
))
q_pred <- as.factor(case_when(
  v_pred >= 0 & a_pred >= 0 ~ 1,
  v_pred >= 0 & a_pred < 0 ~ 4,
  v_pred < 0 & a_pred >= 0 ~ 2,
  v_pred < 0 & a_pred < 0 ~ 3
))
table(test=q_test, pred=q_pred)
sum(q_test == q_pred)/nrow(test)

## emotion

emo_pred <- case_when(
    30 > Angle | Angle == 360 ~ "Excited",
    30 <= Angle & 60 > Angle ~ "Pleased", 
    60 <= Angle & 90 > Angle ~ "Happy",
    90 <= Angle & 120 > Angle ~ "Annoying",
    120 <= Angle & 150 > Angle ~ "Nervous",
    150 <= Angle & 180 > Angle ~ "Angry",
    180 <= Angle & 210 > Angle ~ "Sad",
    210 <= Angle & 240 > Angle ~ "Sleepy", 
    240 <= Angle & 270 > Angle ~ "Bored",
    270 <= Angle & 300 > Angle ~ "Relaxed",
    300 <= Angle & 330 > Angle ~ "Calm",
    330 <= Angle & 360 > Angle ~ "Peaceful")
table(test=emo_test, pred=emo_pred)
sum(as.factor(emo_test)==as.factor(emo_pred))/length(emo_test)
ggplot(data.frame(v_pred, a_pred, emo_pred), aes(x=v_pred, y=a_pred, color=emo_pred))+
  geom_point()
summary(as.factor(temp$Emotion))

## error analysis
# functions
# generate points on ellipse
generate_ellipse_points <- function(center, a, b, angle_deg, n = 1000) {
  t <- seq(0, 2*pi, length.out = n)
  x <- a * cos(t)
  y <- b * sin(t)
  
  theta <- angle_deg * pi / 180
  x_rot <- x * cos(theta) - y * sin(theta)
  y_rot <- x * sin(theta) + y * cos(theta)
  
  data.frame(
    x = x_rot + center[1],
    y = y_rot + center[2]
  )
}

# generate points in ellipse
generate_filled_ellipse_points <- function(center, a, b, angle_deg, n = 1000) {
  r <- sqrt(runif(n))
  theta <- runif(n, 0, 2*pi)
  x_unit <- r * cos(theta)
  y_unit <- r * sin(theta)
  
  x_ell <- a * x_unit
  y_ell <- b * y_unit
  
  angle_rad <- angle_deg * pi / 180
  x_rot <- x_ell * cos(angle_rad) - y_ell * sin(angle_rad)
  y_rot <- x_ell * sin(angle_rad) + y_ell * cos(angle_rad)
  
  x_final <- x_rot + center[1]
  y_final <- y_rot + center[2]
  
  data.frame(x = x_final, y = y_final)
}


# calculate the area of ellipse in each area
get_sector_distribution <- function(ellipse_points) {
  angles <- (atan2(ellipse_points$y, ellipse_points$x) * 180 / pi) %% 360
  sector_id <- floor(angles / 30) + 1
  prop <- table(factor(sector_id, levels = 1:12)) / nrow(ellipse_points)
  return(as.numeric(prop))
}

# draw sectors
draw_12_sectors <- function(radius = 10) {
  center_x <- 0
  center_y <- 0
  angles <- seq(0, 330, by = 30) * pi / 180
  for (theta in angles) {
    x_end <- radius * cos(theta)
    y_end <- radius * sin(theta)
    segments(center_x, center_y, x_end, y_end, col = "lightgray", lty = 2)
  }
}

# post lasso ols
coef_v <- coef(cv_lasso_v, s="lambda.min")
coef_a <- coef(cv_lasso_a, s="lambda.min")
id_v <- which(coef_v != 0)
id_a <- which(coef_a != 0)
names_v <- rownames(coef_v)[id_v][-1]
names_a <- rownames(coef_a)[id_a][-1]
X_v <- X[, names_v]
X_a <- X[, names_a]
test_X_v <- test_X[, names_v]
test_X_a <- test_X[, names_a]

ols_v <- lm(Y_valence ~ ., data=as.data.frame(X_v))
ols_a <- lm(Y_arousal ~ ., data=as.data.frame(X_a))

# make prediction
ols_pred_v <- predict(ols_v, newdata=as.data.frame(test_X_v), se.fit=TRUE)
ols_pred_a <- predict(ols_a, newdata=as.data.frame(test_X_a), se.fit=TRUE)
chi_sq_val <- qchisq(0.95, df=2)
emotions <- c(1:12)
names(emotions) <- c("Excited", "Pleased", "Happy", "Annoying", "Nervous", 
                     "Angry", "Sad", "Sleepy", "Bored", "Relaxed", 
                     "Calm", "Peaceful")
chi_sq_val <- qchisq(0.95, df=2)
true_emo <- emo_test
error_v <- ols_pred_v
error_a <- ols_pred_a
#error_index <- which(emo_test != emo_pred)
#true_emo <- emo_test[error_index]
#error_v <- ols_pred_v[error_index]
#error_a <- ols_pred_a[error_index]



# plot
plot(NA,
     xlim = c(-1, 1), ylim = c(-1, 1),
     xlab = "Predicted Valence", ylab = "Predicted Arousal",
     main = "Error Ellipses")
draw_12_sectors()
abline(h = 0, v = 0, col = "black", lty = 1)
around <- generate_ellipse_points(center = c(error_v$fit[10], error_a$fit[10]),
                                  a = error_v$se.fit[10] * chi_sq_val, 
                                  b = error_a$se.fit[10] * chi_sq_val,
                                  angle_deg = 0)
# 1, 2, 10, 20, 200
#pts <- generate_filled_ellipse_points(center = c(correct_v[i], correct_a[i]),
#                                      a = sqrt(sigma[1, 1] * chi_sq_val), 
#                                      b=sqrt(sigma[2, 2] * chi_sq_val),
#                                      angle_deg = 30)


lines(around, col = "red")



## error analysis

# ana_index <- sample(error_index, 5)
ana_re <- matrix(0, nrow=length(emo_test), ncol = 3)

j = 1

for (i in 1:length(emo_test)) {
  target_emo <- true_emo[i]
  ellipse_pts <- generate_ellipse_points(center = c(error_v$fit[i], error_a$fit[i]),
                          a = error_v$se.fit[i] * chi_sq_val, 
                          b = error_a$se.fit[i] * chi_sq_val,
                          angle_deg = 0)
  sector_props <- get_sector_distribution(ellipse_pts)
  names(sector_props) <- c(1:12)
  re <- order(sector_props, decreasing=TRUE)[1:3]
  ana_re[j, ] <- re
  j <- j + 1
}


# comparing true emotions with the top 1st percentage
# sum(emotions[true_emo] == ana_re[, 1])/nrow(ana_re)

ana_re
ana_re <- cbind(ana_re, emotions[true_emo])
no_of_error <- sum(apply(ana_re, 1, function(row) !(row[4] %in% row[1:3])))
no_of_error
1 - no_of_error/nrow(ana_re)
















####### multinom
data <- train %>%
  select(-c(arousal_mean, valence_mean, arousal_std, valence_std))
model <- multinom(Emotion ~ ., data)
test_data <- test %>%
  select(-c(arousal_mean, valence_mean, arousal_std, valence_std))
pred <- predict(model, newdata=test_data, type="class")
sum(pred==test_data[,"Emotion"])/nrow(test)
table(test=test_data$Emotion, pred=pred)

# multinom with quadrant
train <- train %>%
  mutate(Q = as.factor(case_when(
    valence_mean >= 0 & arousal_mean >= 0 ~ 1,
    valence_mean >= 0 & arousal_mean < 0 ~ 4,
    valence_mean < 0 & arousal_mean >= 0 ~ 2,
    valence_mean < 0 & arousal_mean < 0 ~ 3
  )))
test <- test %>%
  mutate(Q = as.factor(case_when(
    valence_mean >= 0 & arousal_mean >= 0 ~ 1,
    valence_mean >= 0 & arousal_mean < 0 ~ 4,
    valence_mean < 0 & arousal_mean >= 0 ~ 2,
    valence_mean < 0 & arousal_mean < 0 ~ 3
  )))
data <- train %>%
  select(-c(arousal_mean, valence_mean, arousal_std, valence_std, Emotion))
model <- multinom(Q ~ ., data)
test_data <- test %>%
  select(-c(arousal_mean, valence_mean, arousal_std, valence_std, Emotion))
pred <- predict(model, newdata=test_data, type="class")
sum(pred==test_data$Q)/nrow(test_data)
table(test=test_data$Q, pred=pred)


############## two-stage multinom
#### first with quadrant, then predict the trageted emotion
train <- train %>%
  mutate(Q = as.factor(case_when(
    valence_mean >= 0 & arousal_mean >= 0 ~ 1,
    valence_mean >= 0 & arousal_mean < 0 ~ 4,
    valence_mean < 0 & arousal_mean >= 0 ~ 2,
    valence_mean < 0 & arousal_mean < 0 ~ 3
  )))
test <- test %>%
  mutate(Q = as.factor(case_when(
    valence_mean >= 0 & arousal_mean >= 0 ~ 1,
    valence_mean >= 0 & arousal_mean < 0 ~ 4,
    valence_mean < 0 & arousal_mean >= 0 ~ 2,
    valence_mean < 0 & arousal_mean < 0 ~ 3
  )))
data <- train %>%
  select(-c(arousal_mean, valence_mean, arousal_std, valence_std, Emotion))
q_model <- multinom(Q ~ ., data)
test_data <- test %>%
  select(-c(arousal_mean, valence_mean, arousal_std, valence_std, Emotion))
q_pred <- predict(q_model, newdata=test_data, type="class")
test_data <- mutate(test_data, Q = q_pred)


# predict emotions
train_data <- train %>%
  select(-c(arousal_mean, valence_mean, arousal_std, valence_std))
e_model <- multinom(Emotion ~ ., train_data)
e_pred <- predict(e_model, newdata=test_data, type="class")
e_true <- test$Emotion
table(test=e_true, pred=e_pred)
sum(as.factor(e_true)==as.factor(e_pred))/length(e_true) # accuracy


cohen.kappa(table(test=e_true, pred=e_pred)) 
# unweighted (0.67, 0.77), 0.72
# weighted   (0.61, 0.77), 0.69

