import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib
matplotlib.use("Agg")  # ważne pod Django / bez GUI
import matplotlib.pyplot as plt


def get_leaf_paths(tree_):
    from collections import deque
    paths = []
    queue = deque([(0, 1)])  # (node_id, depth liczony od 1)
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


def train_and_describe_tree(csv_path, target_col, criterion="entropy", test_size=0.3):
    # 1. Wczytanie danych
    df = pd.read_csv(csv_path)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 2. Podział 70/30 z zachowaniem proporcji klas
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    # 3. Model ID3 (entropy)
    clf = DecisionTreeClassifier(
        criterion=criterion,
        random_state=42
    )
    clf.fit(X_train, y_train)

    # 4. Ewaluacja
    y_pred_train = clf.predict(X_train)
    y_pred_test = clf.predict(X_test)

    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)

    print("=== PODSTAWOWE INFO O DRZEWIE ===")
    print(f"Liczba węzłów: {clf.tree_.node_count}")
    print(f"Maksymalna głębokość drzewa: {clf.tree_.max_depth}")

    leaf_path_lengths = get_leaf_paths(clf.tree_)
    max_path_length = max(leaf_path_lengths)
    min_path_length = min(leaf_path_lengths)

    print("\n=== ŚCIEŻKI DO LIŚCI ===")
    print(f"Liczba ścieżek do liści: {len(leaf_path_lengths)}")
    print(f"Najkrótsza ścieżka: {min_path_length}")
    print(f"Najdłuższa ścieżka: {max_path_length}")
    print(f"Średnia długość ścieżki: {sum(leaf_path_lengths) / len(leaf_path_lengths):.2f}")

    print("\n=== DOKŁADNOŚĆ ===")
    print(f"Accuracy train: {acc_train:.3f}")
    print(f"Accuracy test:  {acc_test:.3f}")

    print("\n=== RAPORT KLASYFIKACJI (test) ===")
    print(classification_report(y_test, y_pred_test))

    # 5. Wizualizacja drzewa do pliku
    plt.figure(figsize=(24, 12))
    plot_tree(
        clf,
        feature_names=X.columns,
        class_names=[str(c) for c in clf.classes_],
        filled=True,
        rounded=True
    )
    plt.title("Drzewo decyzyjne – ID3")
    plt.tight_layout()
    plt.savefig("tree_plot.png", dpi=150)
    plt.close()

    return clf
