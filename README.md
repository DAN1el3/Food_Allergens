# Food Allergens
Progetto sviluppato per il corso di INGEGNERIA DELLA CONOSCENZA (a.a. 2025/2026)
Università degli Studi di Bari "Aldo Moro"

## Descrizione del progetto
Food Allergens è un sistema ibrido che combina modelli di **Machine Learning** (supervisionato e non supervisionato) e **Ontologie Semantiche** per l'analisi e la classificazione degli allergeni alimentari.

L'obiettivo è analizzare come diverse tecniche di Intelligenza Artificiale possano supportare l'identificazione di ingredienti pericolosi e inferire la sicurezza degli alimenti.

Il progetto include:

- **preprocessamento** e pulizia del dataset degli ingredienti alimentari
- **addestramento di modelli supervisionati** per la classificazione (KNN, Decision Tree, Random Forest, SVM) con ottimizzazione dei parametri e Cross-Validation
- **analisi non supervisionata** tramite Clustering (K-Means) per esplorare raggruppamenti naturali nei dati
- **costruzione e ragionamento su un'Ontologia** (tramite *Owlready2*) per dedurre automaticamente se un alimento è "Sicuro" o "Pericoloso" basandosi sulle relazioni tra ingredienti
- **confronto delle performance** tra i vari modelli in termini di accuratezza, precisione, recall e F1-score


## Autore

Natrella Daniele — Università degli Studi di Bari "Aldo Moro"
