import data_loader
import supervised_ml
import unsupervised_ml
import ontology
import visualizer
import pandas as pd

def main():
    # 1. Caricamento Dati
    df, df_int, X_train, X_test, y_train, y_test, features, target = data_loader.carica_e_prepara_dati('food_ingredients_and_allergens.csv')

    # 2. EDA (Grafico correlazione)
    visualizer.plot_correlation(df_int)
    
    # 2.1 EDA (Grafico distribuzione Ingredienti vs Prediction)
    visualizer.plot_ingredient_distribution(df)

    # 3. Supervised Learning
    results_df = supervised_ml.run_supervised_models(X_train, X_test, y_train, y_test, features, target)
    
    # 4. Grafico Comparativo Finale
    visualizer.plot_comparison(results_df)

    # 5. Unsupervised Learning (K-Means)
    unsupervised_ml.run_kmeans(df_int, features)

    # 6. Ontologia (Ottieniamo Onto + DataFrame dei risultati)
    onto, df_output_onto = ontology.build_and_reason(df)
    
    
    print("\n--- RISULTATI ONTOLOGIA ---")
    print("Popolamento completato.")
    print(f"Numero alimenti: {len(list(onto.Alimento.instances()))}")
    print(f"Numero allergeni: {len(list(onto.Allergene.instances()))}")
    
    print("\nDistribuzione inferita:")
    print(df_output_onto["Stato"].value_counts())
    
    print("\nPrime 10 righe inferite:")
    pd.set_option('display.max_rows', None) 
    print(df_output_onto.head(10))
    
    # 7. Test finale Ontologia 
    print("\n--- TEST SPECIFICI ---")
    print(ontology.chiedi_all_ontologia(onto, "Almond Cookies"))
    print(ontology.chiedi_all_ontologia(onto, "Greek Yogurt"))
    print(ontology.chiedi_all_ontologia(onto, "Apple"))

if __name__ == "__main__":
    main()