import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_dataset(path, rows=None):

    print("Loading dataset...")

    data = pd.read_csv(path, nrows=rows).astype("float32")

    labels = data.iloc[:,0]
    images = data.iloc[:,1:].values

    images = images.reshape(images.shape[0],28,28)

    images = images/255.0

    X_train, X_test, y_train, y_test = train_test_split(
        images,
        labels,
        test_size=0.2,
        random_state=42
    )

    X_train = X_train.reshape(-1,28,28,1)
    X_test = X_test.reshape(-1,28,28,1)

    print("Training samples:",X_train.shape[0])
    print("Testing samples:",X_test.shape[0])

    return X_train,X_test,y_train,y_test