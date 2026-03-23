import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Dropout
from tensorflow.keras.losses import BinaryCrossentropy

# Load data from CSV file
weather_data = pd.read_csv("weather_simple.csv",
                           names=["MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine", "RainTomorrow"],
                           skiprows=1)

weather_in = weather_data.copy()
weather_rain = weather_in.pop('RainTomorrow')
weather_in = np.array(weather_in)
print(weather_in)
print(weather_rain)

# Define the model
model = Sequential([
    Dense(32, activation='relu', input_shape=(weather_in.shape[1],)),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(optimizer='adam',
              loss=BinaryCrossentropy(from_logits=False),
              metrics=['accuracy'])

# Train the model
model.fit(weather_in, weather_rain, epochs=50)

# Evaluate the model
print('\nSimple Evaluation')
test_loss, test_acc = model.evaluate(weather_in, weather_rain)
print(f'Test accuracy: {test_acc}')