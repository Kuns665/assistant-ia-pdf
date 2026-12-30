
import os
import re
import io
import requests

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from rank_bm25 import BM25Okapi


app = FastAPI(title="Assistant IA pour documents PDF")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 1. Nettoyage et tokenisation
# --------------------------------------------------

def mots(texte):
    texte = texte.lower()

    # Normalisation de certains caractères accentués
    texte = (
        texte.replace("é", "e")
             .replace("è", "e")
             .replace("ê", "e")
             .replace("ë", "e")
             .replace("à", "a")
             .replace("â", "a")
             .replace("ù", "u")
             .replace("û", "u")
             .replace("ô", "o")
             .replace("î", "i")
             .replace("ï", "i")
             .replace("ç", "c")
    )

    return re.findall(r"\w+", texte)


# --------------------------------------------------
# 2. Extraction et découpage du PDF
# --------------------------------------------------

def decouper(contenu, taille=1000, chevauchement=250):

    passages = []

    lecteur = PdfReader(io.BytesIO(contenu))

    for numero, page in enumerate(lecteur.pages, start=1):

        texte = page.extract_text() or ""

        texte = re.sub(r"\s+", " ", texte).strip()

        if not texte:
            continue

        debut = 0

        while debut < len(texte):

            morceau = texte[debut:debut + taille]

            passages.append({
                "page": numero,
                "texte": morceau,
                "contenu": f"[Page {numero}] {morceau}"
            })

            debut += taille - chevauchement

    return passages


# --------------------------------------------------
# 3. Enrichissement de la question
# --------------------------------------------------

def enrichir_question(question):

    q = question.lower()

    mots_supplementaires = []

    if "objectif" in q:

        mots_supplementaires.extend([
            "objectifs du projet",
            "but du projet",
            "finalites",
            "promouvoir produits malgaches",
            "vente distribution",
            "experience client",
            "fournisseurs livreurs",
            "communication support"
        ])

    if "fonctionnalite" in q or "fonctionnalités" in q:

        mots_supplementaires.extend([
            "fonctionnalites",
            "services",
            "gestion",
            "commandes",
            "clients",
            "fournisseurs"
        ])

    if "technologie" in q or "technologies" in q:

        mots_supplementaires.extend([
            "technologies",
            "langages",
            "framework",
            "outils"
        ])

    return question + " " + " ".join(mots_supplementaires)


# --------------------------------------------------
# 4. Recherche des passages pertinents
# --------------------------------------------------

def rechercher_passages(passages, question):

    corpus = [mots(p["texte"]) for p in passages]

    bm25 = BM25Okapi(corpus)

    question_enrichie = enrichir_question(question)

    scores = bm25.get_scores(mots(question_enrichie))

    # Classement des passages par pertinence
    classement = sorted(
        range(len(passages)),
        key=lambda i: scores[i],
        reverse=True
    )

    selection = set()

    # Sélection des 8 meilleurs passages
    for i in classement[:8]:

        if scores[i] > 0:
            selection.add(i)

    # Recherche ciblée des objectifs du projet
    if "objectif" in " ".join(mots(question)):

        for i, passage in enumerate(passages):

            texte = " ".join(mots(passage["texte"]))

            est_titre_objectifs = (
                re.search(
                    r"objectifs?\s+(du|de|d)?\s*projet",
                    texte
                )
                or "ces objectifs sont" in texte
            )

            if est_titre_objectifs:

                # Ajouter le passage contenant le titre
                selection.add(i)

                # Ajouter les 8 passages suivants,
                # même s'ils appartiennent à d'autres pages
                for voisin in range(
                    i + 1,
                    min(i + 9, len(passages))
                ):
                    selection.add(voisin)

    # Remettre les passages dans l'ordre du PDF
    selection = sorted(selection)

    return [
        passages[i]["contenu"]
        for i in selection
    ]


# --------------------------------------------------
# 5. Route d'accueil
# --------------------------------------------------

@app.get("/")
def accueil():

    return {
        "statut": "API en ligne",
        "application": "Assistant IA pour documents PDF"
    }


# --------------------------------------------------
# 6. Route de question / réponse
# --------------------------------------------------

@app.post("/ask")
def ask(
    fichier: UploadFile = File(...),
    question: str = Form(...)
):

    contenu = fichier.file.read()

    if len(contenu) > 5_000_000:

        raise HTTPException(
            status_code=413,
            detail="PDF trop gros (5 Mo maximum)."
        )

    if not question.strip():

        raise HTTPException(
            status_code=400,
            detail="Veuillez saisir une question."
        )

    try:

        passages = decouper(contenu)

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=f"PDF illisible : {str(e)}"
        )

    if not passages:

        raise HTTPException(
            status_code=400,
            detail="Aucun texte trouvé dans le PDF."
        )

    # Recherche améliorée
    extraits = rechercher_passages(
        passages,
        question
    )

    contexte = "\n\n".join(extraits)

    cle = os.environ.get("GROQ_API_KEY")

    if not cle:

        raise HTTPException(
            status_code=500,
            detail="La clé API Groq est absente."
        )

    # --------------------------------------------------
    # 7. Appel du modèle Groq
    # --------------------------------------------------

    try:

        reponse = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",

            headers={
                "Authorization": f"Bearer {cle}",
                "Content-Type": "application/json"
            },

            json={
                "model": "openai/gpt-oss-20b",
                "max_tokens": 1500,

                "messages": [
                    {
                        "role": "system",

                        "content": """
Tu es un assistant spécialisé dans l'analyse
de documents PDF.

Règles obligatoires :

1. Réponds en français.
2. Utilise uniquement les informations présentes
   dans les extraits fournis.
3. Ne prétends jamais qu'une information est absente
   si elle figure dans les extraits.
4. Si une question demande une liste complète,
   donne tous les éléments présents dans le contexte.
5. Organise les réponses en listes lorsque c'est utile.
6. Cite les numéros de page présents dans les extraits.
7. Si les extraits ne permettent pas de répondre,
   indique honnêtement que l'information n'a pas
   été retrouvée.
8. Ne complète jamais les informations manquantes
   avec des suppositions.
"""
                    },

                    {
                        "role": "user",

                        "content": f"""
EXTRAITS DU DOCUMENT PDF :

{contexte}

QUESTION :

{question}

Réponds précisément à la question en utilisant
les extraits fournis.
"""
                    }
                ]
            },

            timeout=90
        )

    except requests.RequestException as e:

        raise HTTPException(
            status_code=502,
            detail=f"Connexion à Groq impossible : {str(e)}"
        )

    if reponse.status_code != 200:

        raise HTTPException(
            status_code=502,
            detail=f"Erreur Groq {reponse.status_code} : "
                   f"{reponse.text[:300]}"
        )

    texte = reponse.json()["choices"][0]["message"]["content"]

    texte = re.sub(
        r"<think>.*?</think>",
        "",
        texte,
        flags=re.S
    ).strip()

    return {
        "reponse": texte
    }
