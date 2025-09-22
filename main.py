import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics



#Data Collection & Processing
gold_dataset = pd.read_csv("gld_price_data.csv")

gold_dataset.head()
gold_dataset.describe()

gold_dataset.shape
gold_dataset.tail()

gold_dataset.info()


#checking the number of missing values
gold_dataset.isnull().sum()

gold_dataset.value_counts()


# Find correlation

correlation = gold_dataset.corr(numeric_only=True)


# constructing a heatmap to understand the correlation
#plt.figure(figsize = (8,8))
#sns.heatmap(correlation, cbar=True, square=True, fmt=".1f", annot=True, annot_kws={"size":8}, cmap="Blues" )
#plt.show()

# correlation values of GLD
#print(correlation["GLD"])

# checking the distribution of the GLD Price 
#sns.histplot(gold_dataset["GLD"], color="green")
#plt.show()

# Split our data
X = gold_dataset.drop(columns=["Date","GLD"], axis=1)
Y = gold_dataset["GLD"]

X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2, random_state=2)

# Model Training
regressor = RandomForestRegressor()
regressor.fit(X_train, Y_train)

X_test_pred = regressor.predict(X_test)

# R squared error
error_score = metrics.r2_score(Y_test, X_test_pred)
print("R squared error : ", error_score)

# Compare the actual values and predicted values in a plot

Y_test = list(Y_test)
plt.plot(Y_test, color="blue", label="Actual Value")
plt.plot(X_test_pred, color="green", label="Predicted Value")
plt.title("Actual Price vs Predicted Price")
plt.xlabel("Number of values")
plt.ylabel("GLD Price")
plt.legend()
plt.show()