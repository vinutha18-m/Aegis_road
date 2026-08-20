import numpy as np
import pandas as pd
import json
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns

def train_and_evaluate(dataset_path="road_telemetry_dataset.csv", model_dir="."):
    print("Loading dataset...")
    if not os.path.exists(dataset_path):
        from generate_data import generate_road_data
        df = generate_road_data(output_path=dataset_path)
    else:
        df = pd.read_csv(dataset_path)
        
    X = df.drop(columns=["road_condition"])
    y = df["road_condition"]
    
    classes = list(y.unique())
    classes.sort()
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=12)
    model.fit(X_train, y_train)
    
    # Save the model
    model_path = os.path.join(model_dir, "model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved to {model_path}")
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    # Report and simple metrics
    report = classification_report(y_test, y_pred, output_dict=True)
    accuracy = float(model.score(X_test, y_test))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Feature Importances
    importances = model.feature_importances_
    features = list(X.columns)
    feature_importance_dict = {feat: float(imp) for feat, imp in zip(features, importances)}
    
    # Multi-class ROC Curve
    # Binarize labels for ROC computation
    y_test_bin = label_binarize(y_test, classes=classes)
    n_classes = len(classes)
    
    roc_curves_dict = {}
    for i, class_name in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        
        # Downsample ROC points to 25 values for lighter JSON weight
        indices = np.linspace(0, len(fpr) - 1, 25, dtype=int)
        downsampled_fpr = fpr[indices].tolist()
        downsampled_tpr = tpr[indices].tolist()
        
        # Make sure start/end are exact
        downsampled_fpr[0], downsampled_fpr[-1] = 0.0, 1.0
        downsampled_tpr[0], downsampled_tpr[-1] = 0.0, 1.0
        
        roc_curves_dict[class_name] = {
            "fpr": downsampled_fpr,
            "tpr": downsampled_tpr,
            "auc": float(roc_auc)
        }
    
    # Compile full metrics JSON
    metrics = {
        "accuracy": accuracy,
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "class_metrics": {
            cls: {
                "precision": report[cls]["precision"],
                "recall": report[cls]["recall"],
                "f1-score": report[cls]["f1-score"],
                "support": int(report[cls]["support"])
            } for cls in classes
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_normalized.tolist(),
        "classes": classes,
        "feature_importances": feature_importance_dict,
        "roc_curves": roc_curves_dict
    }

    
    metrics_path = os.path.join(model_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {metrics_path}")
    
    # Generate and save Static Visualizations
    plt.style.use('dark_background')
    
    # 1. Confusion Matrix Plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=classes, yticklabels=classes, cbar=False)
    plt.title("Normalized Confusion Matrix")
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.savefig(os.path.join(model_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    
    # 2. ROC Curve Plot
    plt.figure(figsize=(8, 6))
    for class_name in classes:
        curve = roc_curves_dict[class_name]
        plt.plot(curve["fpr"], curve["tpr"], label=f"{class_name} (AUC = {curve['auc']:.2f})")
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(model_dir, "roc_curve.png"), dpi=150)
    plt.close()
    
    print("Evaluation plots generated successfully.")
    return metrics

if __name__ == "__main__":
    train_and_evaluate()
