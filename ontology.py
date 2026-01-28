from owlready2 import *
import pandas as pd

def build_and_reason(df):
    print("\n--- Costruzione Ontologia ---")
    onto = get_ontology("http://www.foodallergens.org/ontology/foodallergens.owl")

    with onto:
        class Alimento(Thing): pass
        class Allergene(Thing): pass
        class contieneAllergene(ObjectProperty):
            domain = [Alimento]; range = [Allergene]
        class AlimentoConAllergeni(Alimento):
            equivalent_to =[Alimento & contieneAllergene.some(Allergene)]
        class AlimentoSenzaAllergeni(Alimento):
            equivalent_to =[Alimento & Not(contieneAllergene.some(Allergene))]

    # Popolamento
    for index, row in df.iterrows():
        nome_p = str(row['Food Product']).strip().replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "")
        alimento_inst = onto.search_one(iri = onto.base_iri + nome_p)
        if not alimento_inst: alimento_inst = Alimento(nome_p)

        stringa_allergeni = str(row['Allergens'])
        lista_nomi = [a.strip() for a in stringa_allergeni.split(',')]
        for nome_a in lista_nomi:
            if nome_a.lower() != "none":
                nome_a_pulito = nome_a.strip().replace(" ", "_").replace("(","").replace(")","")
                allergene_inst = onto.search_one(iri = onto.base_iri + nome_a_pulito)
                if not allergene_inst: allergene_inst = Allergene(nome_a_pulito)
                if allergene_inst not in alimento_inst.contieneAllergene:
                    alimento_inst.contieneAllergene.append(allergene_inst)

    # Ragionatore
    sync_reasoner(infer_property_values=True)


    # --- CREAZIONE OUTPUT DATAFRAME ---
    results = []
    AlimentoConAllergeni = onto.search_one(iri=onto.base_iri + "AlimentoConAllergeni")
    AlimentoSenzaAllergeni = onto.search_one(iri=onto.base_iri + "AlimentoSenzaAllergeni")

    for alimento in onto.Alimento.instances():
        if alimento in AlimentoConAllergeni.instances():
            stato = "Contiene allergeni"
        elif alimento in AlimentoSenzaAllergeni.instances():
            stato = "Non contiene allergeni"
        else:
            stato = "Non classificato"

        results.append({
            "Alimento": alimento.name,
            "Numero_allergeni_espliciti": len(alimento.contieneAllergene),
            "Stato": stato
        })

    df_output = pd.DataFrame(results)
    
    # Restituisce sia l'ontologia (per le query) sia il dataframe (per la stampa)
    return onto, df_output

def chiedi_all_ontologia(onto, nome_prodotto):
    nome_clean = nome_prodotto.strip().replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "")
    prodotto = onto.search_one(iri = onto.base_iri + nome_clean)

    if not prodotto: return f"Prodotto '{nome_prodotto}' non trovato."
    
    AlimentoConAllergeni = onto.search_one(iri=onto.base_iri + "AlimentoConAllergeni")
    AlimentoSenzaAllergeni = onto.search_one(iri=onto.base_iri + "AlimentoSenzaAllergeni")

    if prodotto in AlimentoConAllergeni.instances():
        return f"[!] PERICOLO: '{nome_prodotto}' classificato come PERICOLOSO."
    elif prodotto in AlimentoSenzaAllergeni.instances():
        return f"[OK] SICURO: '{nome_prodotto}' classificato come SICURO."
    else:
        return f"[-] NEUTRO: '{nome_prodotto}' non ha allergeni espliciti."