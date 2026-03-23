import numpy as np
import pandas as pd
import yfinance as yf
import datetime as dt
import matplotlib.pyplot as plt
import math
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM
from keras.layers import Dense
from keras.layers import SimpleRNN
from keras.layers import Dropout
from keras.layers import GRU, Bidirectional
from keras.optimizers import SGD
from sklearn import metrics
from sklearn.metrics import mean_squared_error


#the start and end date
start_date = dt.datetime(2020,4,1)
end_date = dt.datetime(2023,4,1)

#loading from yahoo finance
data = yf.download("GOOGL",start_date, end_date)

pd.set_option('display.max_rows', 4)
pd.set_option('display.max_columns',5)
print(data)

# Setting 80 percent data for training
training_data_len = math.ceil(len(data) * .8)

#Splitting the dataset
train_data = data[:training_data_len].iloc[:,:]
test_data = data[training_data_len:].iloc[:,:]
print(train_data.shape, test_data.shape)

# Selecting Open Price values
dataset_train = train_data.Open.values
# Reshaping 1D to 2D array
dataset_train = np.reshape(dataset_train, (-1,1))
print(dataset_train.shape)

scaler = MinMaxScaler(feature_range=(0,1))
# scaling dataset
scaled_train = scaler.fit_transform(dataset_train)
print(scaled_train[:5])

# Selecting Open Price values
dataset_test = test_data.Open.values
# Reshaping 1D to 2D array
dataset_test = np.reshape(dataset_test, (-1,1))
# Normalizing values between 0 and 1
scaled_test = scaler.fit_transform(dataset_test)
print(*scaled_test[:5])

X_train = []
y_train = []
for i in range(50, len(scaled_train)):
    X_train.append(scaled_train[i-50:i, 0])
    y_train.append(scaled_train[i, 0])
    if i <= 51:
        print(X_train)
        print(y_train)
        print()

X_test = []
y_test = []
for i in range(50, len(scaled_test)):
    X_test.append(scaled_test[i-50:i, 0])
    y_test.append(scaled_test[i, 0])

# The data is converted to Numpy array
X_train, y_train = np.array(X_train), np.array(y_train)

#Reshaping
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1],1))
y_train = np.reshape(y_train, (y_train.shape[0],1))
print("X_train :",X_train.shape,"y_train :",y_train.shape)

# The data is converted to numpy array
X_test, y_test = np.array(X_test), np.array(y_test)

#Reshaping
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1],1))
y_test = np.reshape(y_test, (y_test.shape[0],1))
print("X_test :",X_test.shape,"y_test :",y_test.shape)

# initializing the LSTM model
regressor = Sequential()

# LSTM layer 1
regressor.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
regressor.add(Dropout(0.2))

# LSTM layer 2
regressor.add(LSTM(units=50, return_sequences=True))
regressor.add(Dropout(0.2))

# LSTM layer 3
regressor.add(LSTM(units=50, return_sequences=True))
regressor.add(Dropout(0.2))

# LSTM layer 4
regressor.add(LSTM(units=50))
regressor.add(Dropout(0.2))

# Output layer (Regression → ไม่ใช้ sigmoid)
regressor.add(Dense(units=1))

# Compile
regressor.compile(optimizer="adam", loss="mean_squared_error")

# Train
regressor.fit(X_train, y_train, epochs=10, batch_size=32)

regressor.summary()


# compiling RNN
regressor.compile(optimizer = "adam",
                  loss = "mean_squared_error",
                  )

# fitting the model
regressor.fit(X_train, y_train, epochs = 10, batch_size = 32)
regressor.summary()

# predictions with X_test data
y_LSTM = regressor.predict(X_test)
print(X_test)
print(len(X_test))

# scaling back from 0-1 to original
y_LSTM_O = scaler.inverse_transform(y_LSTM)
print(y_LSTM_O)
print(len(y_LSTM_O))

#Plot for RNN predictions
plt.plot(train_data.index[150:], train_data.Open[150:], label = "train_data", color = "b")
plt.plot(test_data.index, test_data.Open, label = "test_data", color = "g")
plt.plot(test_data.index[50:], y_LSTM_O, label = "y_LSTM", color = "brown")
plt.legend()
plt.title("Basic LSTM")
plt.xlabel("Days")
plt.ylabel("Open price")

plt.show()