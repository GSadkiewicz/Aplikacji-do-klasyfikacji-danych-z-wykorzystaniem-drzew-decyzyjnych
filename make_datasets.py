import pandas as pd
from sklearn.datasets import load_iris, load_wine

def df_from_sklearn_dataset(loader_func):
    data = loader_func()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["class"] = data.target       # tak samo jak w car_evaluation: kolumna 'class'
    return df

df_iris = df_from_sklearn_dataset(load_iris)
df_iris.to_csv("iris.csv", index=False)

df_wine = df_from_sklearn_dataset(load_wine)
df_wine.to_csv("wine.csv", index=False)

print("Zapisano iris.csv i wine.csv")
