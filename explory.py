from llm_sdk.llm_sdk import Small_LLM_Model
import json

model = Small_LLM_Model()

# 1. Encoder un texte simple
text = "The sum of 2 and 3 is"
token_ids = model.encode(text)
print("Texte:", repr(text))
print("Token ids:", token_ids)
print("Nombre de tokens:", len(token_ids))

# 2. Charger le vocabulaire
vocab_path = model.get_path_to_vocab_file()
with open(vocab_path, "r") as f:
    vocab = json.load(f)

print("\nType de l'objet vocab:", type(vocab))
print("Nombre d'entrées:", len(vocab))

id_to_text={v:k for k, v in vocab.items()}
print(id_to_text[18])

digits = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"}
allowed_ids = [id_ for id_, text in id_to_text.items() if text in digits]
print("Nombre de tokens autorisés:", len(allowed_ids))
print("Exemples:", allowed_ids[:5])
# # Affiche les 5 premières entrées pour voir le format exact
# for i, (k, v) in enumerate(vocab.items()):
#     print(f"  {k!r} -> {v!r}")
#     if i >= 4:
#         break

# # 3. Obtenir les logits pour ce prompt
import torch
# input_tensor = torch.tensor([token_ids])
prompt="The result is"
token_ids = model.encode(prompt)
flat_ids = token_ids[0].tolist()
logits = model.get_logits_from_input_ids(flat_ids)
print("Type de logits:", type(logits))
print("Longueur:", len(logits))
print("Type du premier élément:", type(logits[0]))
# print("\nForme du tensor de logits:", logits.shape)

#
import math

# 1. Créer une copie des logits, tous mis à -inf sauf les tokens autorisés
filtered_logits = [-math.inf] * len(logits)
for id_ in allowed_ids:
    filtered_logits[id_] = logits[id_]

# 2. Trouver l'id du token avec le score le plus élevé PARMI les autorisés
best_id = filtered_logits.index(max(filtered_logits))

# 3. Retrouver le texte de ce token
print("Meilleur chiffre choisi:", id_to_text[best_id])


#test avec les accolades manquants ...
import json

def est_prefixe_valide(candidat: str) -> bool:
    nb_guillemets = candidat.count('"')
    dans_une_string = nb_guillemets % 2 == 1

    completion = ""
    if dans_une_string:
        completion += '"'

    nb_accolades_ouvertes = candidat.count('{') - candidat.count('}')
    nb_crochets_ouverts = candidat.count('[') - candidat.count(']')

    completion += "}" * nb_accolades_ouvertes
    completion += "]" * nb_crochets_ouverts

    essai = candidat + completion
    try:
        json.loads(essai)
        return True
    except json.JSONDecodeError:
        return False

print(est_prefixe_valide('{"a": 5'))       # devrait être ?
print(est_prefixe_valide('{"a": "hell'))   # devrait être ?
print(est_prefixe_valide('{"a": 5}'))      # devrait être ?
print(est_prefixe_valide('hello'))         # devrait être ?

#test
texte_genere = '{"a": '

allowed_ids = []
for id_, texte_token in id_to_text.items():
    candidat = texte_genere + texte_token
    if est_prefixe_valide(candidat):
        allowed_ids.append(id_)

print("Nombre de tokens valides à cette étape:", len(allowed_ids))
