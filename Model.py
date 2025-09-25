import numpy as np
import pandas as pd

# Load the dataset from .csv file
df = pd.read_csv("ccpp.csv")

# Rename columns
df.rename(columns={'AT': 'Average Temperature', 'V': 'Exhaust Vacuum','AP': 'Ambient Pressure',
                   'RH': 'Relative Humidity ','PE': 'Net Hourly Electrical Energy Output'}, inplace=True)
df.head()
# Number of rows
print(df.shape)

# Dealing With the Missing Values
df.isnull().sum()
df.info()
df.describe()
df.corr()["Net Hourly Electrical Energy Output"].sort_values(ascending=False)
import matplotlib.pyplot as plt
import seaborn as sns

# Visualize the correlation with seaborn heatmap
plt.figure(figsize=(8, 6))
correlation = df.corr()
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.show()
sns.pairplot(df,
                 markers=".",
                 kind='reg',
                 diag_kind="auto",
                 plot_kws={'line_kws':{'color':'#aec6cf'},
                           'scatter_kws': {'alpha': 0.5,
                                           'color': '#82ad32'}},

                 diag_kws= {'color': '#82ad32'})
predictors = df.drop("Net Hourly Electrical Energy Output", axis=1).values
targets = df["Net Hourly Electrical Energy Output"].values
print(predictors)
print(targets)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(predictors,targets, test_size=0.2, random_state=42)

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)
from sklearn.preprocessing import StandardScaler

# Initialize the scaler
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(X_train)
print(X_test)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

def get_new_model():
  # Set up the model
  model = Sequential()
  model.add(Dense(6, activation='relu'))
  model.add(Dense(6, activation='relu'))

  # For a regression task, we do not need to add an activation function to the output layer
  model.add(Dense(1))

  return model
# Specify the model
model = get_new_model()

# Compile the model
model.compile(optimizer = 'adam', loss="mean_squared_error")

# Define early_stopping_monitor
early_stopping_monitor = EarlyStopping(monitor='val_loss', patience=4)

# Fit the model
history = model.fit(x=X_train, y=y_train, epochs=100, batch_size=32, validation_data=(X_test,y_test), callbacks=[early_stopping_monitor])
plt.style.use("ggplot")
pd.DataFrame(model.history.history).plot(figsize=(12,10))
predictions = model.predict(X_test)
plt.figure(figsize=(12,10))
sns.scatterplot(x = np.ravel(predictions),y = y_test)
plt.title("The Scatterplot of Relationship between Actual Values and Predictions")
plt.xlabel("Predictions")
plt.ylabel("Actual Values")
from sklearn import metrics
print("MAE:", metrics.mean_absolute_error(y_test, predictions))
print ("MSE:", metrics.mean_squared_error(y_test, predictions))
print("RMSE:", np.sqrt(metrics.mean_squared_error(y_test, predictions)))
print(metrics.explained_variance_score(y_test, predictions))