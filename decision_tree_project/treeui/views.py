import os
import pandas as pd
from django.conf import settings
from django.shortcuts import render
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from .forms import UploadFileForm

import matplotlib
matplotlib.use("Agg")  # rysowanie bez okna GUI
import matplotlib.pyplot as plt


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


def upload_and_show_tree(request):
    tree_image_url = None
    tree_info = None
    error_msg = None

    if request.method == "POST":
        form = UploadFileForm(request.POST, request.FILES)
        if form.is_valid():
            f = request.FILES['file']
            try:
                df = pd.read_csv(f)

                target_col = "class"  # nazwa kolumny z etykietą
                if target_col not in df.columns:
                    error_msg = f"Brak kolumny '{target_col}' w pliku."
                else:
                    X = df.drop(columns=[target_col])
                    y = df[target_col]

                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y,
                        test_size=0.3,
                        random_state=42,
                        stratify=y
                    )

                    clf = DecisionTreeClassifier(
                        criterion="entropy",  # ID3-style
                        random_state=42
                    )
                    clf.fit(X_train, y_train)

                    leaf_path_lengths = get_leaf_paths(clf.tree_)
                    tree_info = {
                        "n_nodes": clf.tree_.node_count,
                        "max_depth": clf.tree_.max_depth,
                        "n_paths": len(leaf_path_lengths),
                        "min_path": min(leaf_path_lengths),
                        "max_path": max(leaf_path_lengths),
                        "avg_path": sum(leaf_path_lengths) / len(leaf_path_lengths),
                    }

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

                    img_name = "uploaded_tree.png"
                    img_path = os.path.join(settings.MEDIA_ROOT, img_name)
                    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
                    plt.savefig(img_path, dpi=150)
                    plt.close()

                    tree_image_url = settings.MEDIA_URL + img_name

            except Exception as e:
                error_msg = f"Błąd przetwarzania pliku: {e}"
    else:
        form = UploadFileForm()

    context = {
        "form": form,
        "tree_image_url": tree_image_url,
        "tree_info": tree_info,
        "error_msg": error_msg,
    }
    return render(request, "treeui/upload.html", context)
