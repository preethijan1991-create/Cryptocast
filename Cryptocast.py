import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    SimpleRNN,
    Dense
)


# ---------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------

st.set_page_config(
    page_title="CryptoCast",
    page_icon="₿",
    layout="wide"
)

st.title("₿ CryptoCast")
st.subheader(
    "Multi-Horizon Bitcoin Forecasting Using RNN"
)

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

df = pd.read_csv("C:/Users/Shiva S R/OneDrive/Desktop/bitcoin (2) - bitcoin (2).csv.csv")

df.columns = df.columns.str.strip()

df['Date'] = pd.to_datetime(
    df['Date'],
    dayfirst=True
)

df = df.sort_values("Date")

df = df.reset_index(drop=True)

df['Price'] = (
    df['Price']
    .astype(str)
    .str.replace(',', '')
    .astype(float)
)

# ---------------------------------------------------
# PRICE SCALING
# ---------------------------------------------------

price_data = df[['Price']]

scaler_price = MinMaxScaler()

scaled_price = scaler_price.fit_transform(
    price_data
)

# ---------------------------------------------------
# SEQUENCE FUNCTION
# ---------------------------------------------------

def create_sequences(
        data,
        lookback=60,
        horizon=1
):

    X = []
    y = []

    for i in range(
        len(data)-lookback-horizon+1
    ):

        X.append(
            data[
                i:i+lookback
            ]
        )

        y.append(
            data[
                i+lookback:
                i+lookback+horizon,
                0
            ]
        )

    return (
        np.array(X),
        np.array(y)
    )

# ---------------------------------------------------
# SIDEBAR MENU
# ---------------------------------------------------

menu = st.sidebar.selectbox(

    "Select Option",

    [

        "1 Day Forecast",

        "3 Day Forecast",

        "7 Day Forecast",

        "Actual vs Predicted",

        "Error Distribution",

        "Forecast Horizon Comparison"

    ]

)

# ---------------------------------------------------
# 1 DAY FORECAST
# ---------------------------------------------------

if menu == "1 Day Forecast":

    X1, y1 = create_sequences(
        scaled_price,
        horizon=1
    )

    split = int(len(X1) * 0.8)

    X_train = X1[:split]
    y_train = y1[:split]

    model = Sequential([

        SimpleRNN(
            64,
            input_shape=(
                X_train.shape[1],
                X_train.shape[2]
            )
        ),

        Dense(
            32,
            activation='relu'
        ),

        Dense(1)

    ])

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    model.fit(
        X_train,
        y_train,
        epochs=10,
        verbose=0
    )

    future = model.predict(
        X1[-1].reshape(
            1,
            X1.shape[1],
            X1.shape[2]
        ),
        verbose=0
    )

    forecast = scaler_price.inverse_transform(
        future.reshape(-1,1)
    )

    st.header("1 Day Forecast")

    st.success(
        f"${forecast[0][0]:,.2f}"
    )

elif menu == "3 Day Forecast":

    X3, y3 = create_sequences(
        scaled_price,
        horizon=3
    )

    split = int(len(X3) * 0.8)

    X_train = X3[:split]
    y_train = y3[:split]

    model = Sequential([

        SimpleRNN(
            64,
            input_shape=(
                X_train.shape[1],
                X_train.shape[2]
            )
        ),

        Dense(
            32,
            activation='relu'
        ),

        Dense(3)

    ])

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    model.fit(
        X_train,
        y_train,
        epochs=10,
        verbose=0
    )

    future = model.predict(
        X3[-1].reshape(
            1,
            X3.shape[1],
            X3.shape[2]
        ),
        verbose=0
    )

    forecast = scaler_price.inverse_transform(
        future.reshape(-1,1)
    )

    st.header("3 Day Forecast")

    for i in range(3):

        st.write(
            f"Day {i+1}: ${forecast[i][0]:,.2f}"
        )

elif menu == "7 Day Forecast":

    X7, y7 = create_sequences(
        scaled_price,
        horizon=7
    )

    split = int(len(X7) * 0.8)

    X_train = X7[:split]
    y_train = y7[:split]

    model = Sequential([

        SimpleRNN(
            64,
            input_shape=(
                X_train.shape[1],
                X_train.shape[2]
            )
        ),

        Dense(
            32,
            activation='relu'
        ),

        Dense(7)

    ])

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    model.fit(
        X_train,
        y_train,
        epochs=10,
        verbose=0
    )

    future = model.predict(
        X7[-1].reshape(
            1,
            X7.shape[1],
            X7.shape[2]
        ),
        verbose=0
    )

    forecast = scaler_price.inverse_transform(
        future.reshape(-1,1)
    )

    st.header("7 Day Forecast")

    for i in range(7):

        st.write(
            f"Day {i+1}: ${forecast[i][0]:,.2f}"
        )

    
# ---------------------------------------------------
# ACTUAL VS PREDICTED
# ---------------------------------------------------
elif menu == "Actual vs Predicted":

    X1, y1 = create_sequences(
        scaled_price,
        horizon=1
    )

    split = int(len(X1) * 0.8)

    X_train = X1[:split]
    X_test = X1[split:]

    y_train = y1[:split]
    y_test = y1[split:]

    model = Sequential([

        SimpleRNN(
            64,
            input_shape=(
                X_train.shape[1],
                X_train.shape[2]
            )
        ),

        Dense(
            32,
            activation='relu'
        ),

        Dense(1)

    ])

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    model.fit(
        X_train,
        y_train,
        epochs=10,
        verbose=0
    )

    pred = model.predict(
        X_test,
        verbose=0
    )

    st.header(
        "Actual vs Predicted Price Curve"
    )

    fig, ax = plt.subplots(
        figsize=(12,5)
    )

    ax.plot(
        y_test[:100],
        label="Actual"
    )

    ax.plot(
        pred[:100],
        label="Predicted"
    )

    ax.legend()

    ax.set_title(
        "RNN Actual vs Predicted"
    )

    st.pyplot(fig)

    

# ---------------------------------------------------
# ERROR DISTRIBUTION
# ---------------------------------------------------

elif menu == "Error Distribution":

    X1, y1 = create_sequences(
        scaled_price,
        horizon=1
    )

    split = int(len(X1) * 0.8)

    X_train = X1[:split]
    X_test = X1[split:]

    y_train = y1[:split]
    y_test = y1[split:]

    model = Sequential([

        SimpleRNN(
            64,
            input_shape=(
                X_train.shape[1],
                X_train.shape[2]
            )
        ),

        Dense(
            32,
            activation='relu'
        ),

        Dense(1)

    ])

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    model.fit(
        X_train,
        y_train,
        epochs=10,
        verbose=0
    )

    pred = model.predict(
        X_test,
        verbose=0
    )

    errors = (

        y_test.flatten()

        -

        pred.flatten()

    )

    st.header(
        "Error Distribution"
    )

    fig, ax = plt.subplots(
        figsize=(10,5)
    )

    ax.hist(
        errors,
        bins=40
    )

    st.pyplot(fig)

# ---------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------

elif menu == "Forecast Horizon Comparison":

    st.header(
        "Forecast Horizon Comparison"
    )

    comparison = pd.DataFrame({

        "Model":[
            "CNN",
            "RNN",
            "LSTM",
            "Transformer"
        ],

        "1D RMSE":[
            0.065600,
            0.030802,
            0.049549,
            0.470948
        ],

        "3D RMSE":[
            0.062479,
            0.026183,
            0.068790,
            0.468744
        ],

        "7D RMSE":[
            0.048581,
            0.034818,
            0.087692,
            0.467477
        ]

    })

    st.dataframe(
        comparison
    )

    fig, ax = plt.subplots(
        figsize=(10,5)
    )

    comparison.set_index(
        "Model"
    ).plot(
        kind="bar",
        ax=ax
    )

    st.pyplot(fig)