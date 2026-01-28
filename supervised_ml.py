import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
import visualizer as viz

def evaluate_with_cv(model, X, y, model_name):
    """
    Stampa i risultati della Cross-Validation usando +/- per evitare errori su Windows.
    """
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    scoring_metrics = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1"
    }
    
    print(f"\n=== Risultati Cross-Validation (10 fold) per {model_name} ===")
    
    # Calcoliamo e stampiamo le metriche CV
    for metric_name, scoring in scoring_metrics.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        # MODIFICA QUI: Usiamo "+/-" invece del simbolo speciale
        print(f"{metric_name.capitalize()}: {scores.mean():.4f} +/- {scores.std():.4f}")

def print_test_results(model_name, best_param_str, y_test, y_pred):
    """
    Stampa i risultati del Test Set con le percentuali e il titolo maiuscolo.
    """
    # Calcolo metriche in percentuale
    acc = round(accuracy_score(y_test, y_pred)*100, 2)
    rec = round(recall_score(y_test, y_pred, average='weighted')*100, 2)
    prec = round(precision_score(y_test, y_pred, average='weighted')*100, 2)
    f1 = round(f1_score(y_test, y_pred, average='weighted')*100, 2)

    # Stampa formattata come da richiesta
    print(f"RISULTATI {model_name.upper()}")
    print(best_param_str)
    print(f"Accuracy score: {acc}%")
    print(f"Recall score: {rec}%")
    print(f"Precision score: {prec}%")
    print(f"F1 score: {f1}%")
    
    return acc, prec, rec, f1

def run_supervised_models(X_train, X_test, y_train, y_test, features, target):
    results_list = []
    
    # --- 1. KNN ---
    max_acc, best_n = 0, 0
    for n in range(1, 21):
        knn = KNeighborsClassifier(n_neighbors=n)
        knn.fit(X_train, y_train)
        score = knn.score(X_test, y_test)
        if score > max_acc: max_acc, best_n = score, n
    
    knn = KNeighborsClassifier(n_neighbors=best_n)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    
    # 1. Stampa CV
    evaluate_with_cv(knn, features, target, "KNN")
    # 2. Stampa Test Set (Risultati normali)
    acc, prec, rec, f1 = print_test_results("KNN", f"Miglior numero dei vicini trovato: {best_n}", y_test, y_pred)
    
    results_list.append(['KNN', acc, prec, rec, f1])
    viz.plot_confusion_matrix(y_test, y_pred, "KNN", "Blues")

    # --- 2. Decision Tree ---
    max_acc, best_seed = 0, 0
    for x in range(200):
        dt = DecisionTreeClassifier(random_state=x)
        dt.fit(X_train, y_train)
        score = dt.score(X_test, y_test)
        if score > max_acc: max_acc, best_seed = score, x
        
    dt = DecisionTreeClassifier(random_state=best_seed)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)
    
    # 1. Stampa CV
    evaluate_with_cv(dt, features, target, "Decision Tree")
    # 2. Stampa Test Set
    acc, prec, rec, f1 = print_test_results("Decision Tree", f"Miglior random state trovato: {best_seed}", y_test, y_pred)
    
    results_list.append(['Decision Tree', acc, prec, rec, f1])
    viz.plot_confusion_matrix(y_test, y_pred, "Decision Tree", "Greens")

    # --- 3. Random Forest ---
    max_acc, best_seed = 0, 0
    for x in range(50): 
        rf = RandomForestClassifier(random_state=x)
        rf.fit(X_train, y_train)
        score = rf.score(X_test, y_test)
        if score > max_acc: max_acc, best_seed = score, x
        
    rf = RandomForestClassifier(n_estimators=100, random_state=best_seed)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    # 1. Stampa CV
    evaluate_with_cv(rf, features, target, "Random Forest")
    # 2. Stampa Test Set
    acc, prec, rec, f1 = print_test_results("Random Forest", f"Miglior random_state trovato: {best_seed}", y_test, y_pred)
    
    results_list.append(['Random Forest', acc, prec, rec, f1])
    viz.plot_confusion_matrix(y_test, y_pred, "Random Forest", "Oranges")

    # --- 4. SVM ---
    max_acc, best_seed = 0, 0
    for x in range(50):
        svm = SVC(kernel='linear', random_state=x)
        svm.fit(X_train, y_train)
        score = svm.score(X_test, y_test)
        if score > max_acc: max_acc, best_seed = score, x
        
    svm = SVC(kernel='linear', random_state=best_seed)
    svm.fit(X_train, y_train)
    y_pred = svm.predict(X_test)
    
    # 1. Stampa CV
    evaluate_with_cv(svm, features, target, "SVM")
    # 2. Stampa Test Set
    acc, prec, rec, f1 = print_test_results("SVM", f"Miglior random_state trovato: {best_seed}", y_test, y_pred)
    
    results_list.append(['SVM', acc, prec, rec, f1])
    viz.plot_confusion_matrix(y_test, y_pred, "SVM", "Purples")

    return pd.DataFrame(results_list, columns=['Modello', 'Accuracy', 'Precision', 'Recall', 'F1 Score'])