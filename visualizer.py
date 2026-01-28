import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_correlation(df_int):
    plt.figure(figsize=(10,8))
    sns.heatmap(df_int.corr(), annot=True, cmap='coolwarm', fmt=".2f", square=True)
    plt.title("Matrice di correlazione - Progetto Food Allergens")
    plt.show()

def plot_ingredient_distribution(df):
    plt.figure(figsize=(15, 8))
    sns.countplot(x="Prediction", hue="Main Ingredient", data=df)
    plt.title('Relazione tra ingrediente principale e la presenza di allergeni')
    plt.legend(title='Ingrediente', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_test, y_pred, title, cmap_color):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap_color,
                xticklabels=['Does not contain', 'Contains'],
                yticklabels=['Does not contain', 'Contains'])
    plt.title(f'Confusion Matrix - {title}')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()

def plot_comparison(results_df):
    df_melted = results_df.melt(id_vars='Modello', var_name='Metrica', value_name='Punteggio')
    
    plt.figure(figsize=(14, 8))
    sns.set_style("whitegrid")

    palette = {
        "Accuracy": "#3498db",  # Blu
        "Precision": "#f1c40f", # Giallo/Ambra
        "Recall": "#2ecc71",    # Verde
        "F1 Score": "#e74c3c"   # Rosso
    }

    ax = sns.barplot(data=df_melted, x='Modello', y='Punteggio', hue='Metrica', palette=palette)
    plt.title('Confronto Performance Modelli: Analisi Allergeni', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Punteggio (%)', fontsize=12)
    plt.ylim(0, 115)
    plt.legend(title='Metriche di Valutazione', loc='upper left', bbox_to_anchor=(1, 1))

    for p in ax.patches:
        if p.get_height() > 0:
            ax.annotate(f'{p.get_height():.1f}%',
                        (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha = 'center', va = 'center', xytext = (0, 9),
                        textcoords = 'offset points', fontsize=9, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_kmeans_results(df_analysis):
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df_analysis, x='Sweetener', y='Fat/Oil', hue='Cluster', style='Prediction', palette='Set1', s=100)
    plt.title('Risultato K-Means: I gruppi trovati corrispondono alla realtà?')
    plt.show()