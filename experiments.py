import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris, load_wine


def get_leaf_paths(tree_):
    from collections import deque
    paths = []
    queue = deque([(0, 1)])
    while queue:
        node_id, depth = queue.popleft()
        left = tree_.children_left[node_id]
        right = tree_.children_right[node_id]
        if left == -1 and right == -1:
            paths.append(depth)
        else:
            if left != -1:
                queue.append((left, depth + 1))
            if right != -1:
                queue.append((right, depth + 1))
    return paths


def run_experiment(name, df, target_col):
    print(f"\n=== ZBIÓR: {name} ===")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    clf = DecisionTreeClassifier(criterion="entropy", random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    leaf_paths = get_leaf_paths(clf.tree_)

    print(f"Liczba węzłów: {clf.tree_.node_count}")
    print(f"Maksymalna głębokość: {clf.tree_.max_depth}")
    print(f"Liczba ścieżek: {len(leaf_paths)}")
    print(f"Najkrótsza ścieżka: {min(leaf_paths)}")
    print(f"Najdłuższa ścieżka: {max(leaf_paths)}")
    print(f"Średnia długość ścieżki: {sum(leaf_paths)/len(leaf_paths):.2f}")
    print(f"Accuracy (test): {acc:.3f}")


def df_from_sklearn_dataset(loader_func):
    data = loader_func()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["class"] = data.target   # ujednolicamy nazwę kolumny jak w car_evaluation
    return df


if __name__ == "__main__":
    # 1) Twój zbiór car z pliku CSV
    df_car = pd.read_csv("car_evaluation_encoded.csv")
    run_experiment("Car Evaluation", df_car, target_col="class")

    # 2) IRIS
    df_iris = df_from_sklearn_dataset(load_iris)
    run_experiment("Iris", df_iris, target_col="class")

    # 3) WINE
    df_wine = df_from_sklearn_dataset(load_wine)
    run_experiment("Wine", df_wine, target_col="class")
