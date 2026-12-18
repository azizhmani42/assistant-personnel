# Assistant personnel intelligent

Un agent qui comprend en **français** des demandes comme

> « J'ai un DS d'IoT le 22 décembre, un rapport à rendre vendredi (priorité haute, 4 h de travail) et je veux réviser le cloud 3 h cette semaine »

crée les tâches, gère les priorités, produit automatiquement un **planning réaliste** (sessions de 30 à 90 min, pauses, heures de travail, durée maximale par jour), détecte les surcharges (« il manque 2 h 30 avant le sam. 19/12 ») et sait **replanifier** quand on termine, reporte une tâche ou change ses préférences.

Projet individuel d'IA avancée — ENSTAB, Digitalisation & Data Analysis — *Hmani Mohamed Aziz*, décembre 2026.

![Interface Streamlit](docs/screenshots/01-interface.png)

## 1. Objectifs

- Construire un **agent LangGraph** complet (un seul graphe, un seul agent) fonctionnant **entièrement en local**, sans GPU, avec un petit modèle (`qwen2.5:3b` via Ollama).
- Faire faire **peu de travail au LLM** : il comprend la phrase (intention + données en JSON validé par Pydantic) ; tout le reste (dates, calcul du planning, base de données, réponse) est du **code Python déterministe**, donc testable.
- Garder une **mémoire persistante** entre les sessions (SQLite) et rester léger (le dépôt fait quelques centaines de Ko).
- Fournir une interface simple (Streamlit), un export `.ics` (Google Agenda / Outlook) et une suite de tests qui s'exécute **sans Ollama**.

## 2. Architecture

![Architecture du graphe LangGraph](docs/architecture.png)

*Le LLM n'intervient qu'à deux endroits : `understand_node` (comprendre la phrase) et, pour une simple conversation, `respond_node`. Tous les autres nœuds sont du code Python déterministe. Si le modèle est injoignable, si une tâche est introuvable ou ambiguë, ou si une valeur est invalide, le graphe passe directement à `respond_node` avec un message d'explication.*

**Principe.** Un message de l'utilisateur entre dans le graphe par `understand_node`, traverse un seul chemin choisi selon son intention, puis ressort de `respond_node`. Le modèle de langage (en bleu) ne fait qu'une chose : transformer la phrase en données structurées. Tout le reste est du code Python déterministe (en blanc) : accès à la base, calcul du planning, rédaction de la réponse. Le graphe n'a pas de mémoire propre : l'état (`State`) est recréé à chaque message, et la mémoire entre deux messages est la base **SQLite** (`data/assistant.db` : tâches, planning, alertes, préférences).

**Les nœuds**

| Nœud | LLM ? | Rôle |
|---|---|---|
| `understand_node` | **Oui** (1 appel) | Reçoit la phrase et la date du jour, produit un JSON (intention + tâches). Le code valide ce JSON avec Pydantic, convertit « vendredi » ou « 22 décembre » en vraie date (`dates.py`) et refuse une date passée. Si le JSON est invalide, un seul nouvel essai est fait en indiquant l'erreur au modèle. |
| `add_tasks_node` | Non | Enregistre les tâches dans SQLite (une tâche du même titre est mise à jour, pas dupliquée). Durée par défaut : 1 h. L'importance est déduite de la phrase (« priorité haute », « pas urgent », DS…) par `importance.py`. |
| `complete_node` | Non | Retrouve la tâche visée malgré les accents, la casse ou les mots manquants, et la marque comme faite. |
| `postpone_node` | Non | Retrouve la tâche et change son échéance. |
| `preferences_node` | Non | Enregistre les heures de travail et la durée maximale par jour. |
| `plan_node` | Non | Appelle l'ordonnanceur (`scheduler.py`) : score de priorité, sessions de 30 à 90 min réparties avant l'échéance, détection de surcharge. Enregistre le planning et les alertes. |
| `show_node` | Non | Lit la base : tâches, planning, alertes, préférences. |
| `respond_node` | Seulement pour `chat` | Construit la réponse en français à partir des résultats réels des outils. Le LLM ne rédige que la conversation libre (ou si `LLM_REPLY=1`). |

**Les arêtes.** Après `understand_node`, une arête conditionnelle (`route_after_understand`) choisit le nœud selon l'intention. Après un ajout, un « terminé », un report ou un changement de préférences, le graphe enchaîne sur `plan_node` pour **replanifier automatiquement** ; une seconde arête conditionnelle (`route_after_edit`) saute cette étape si l'action a échoué. Enfin `plan_node`, `show_node` et les cas particuliers aboutissent à `respond_node`, puis le graphe se termine.

**Exemple pas à pas.** Message : « J'ai un rapport à rendre lundi (priorité haute, 4 h) » (un vendredi).

1. `understand_node` : le LLM répond `{"intent": "add_tasks", "tasks": [{"title": "Rapport", "due": "lundi", "duration_h": 4, "importance": 3}]}`. Le code convertit « lundi » en 21/12/2026 et valide la structure.
2. L'arête conditionnelle envoie vers `add_tasks_node` : la tâche est enregistrée (importance 3, car « priorité haute » figure dans la phrase).
3. `add_tasks_node` enchaîne sur `plan_node` : l'ordonnanceur répartit les 4 h sur vendredi (1 h 30), samedi (1 h 30) et dimanche (1 h), et garde le lundi comme marge.
4. `respond_node` assemble la réponse à partir de ces résultats : « Tâche ajoutée : « Rapport » (lun. 21/12, 4 h, importance 3). Planning calculé : 3 sessions, 4 h au total… ». Aucun appel au LLM.

**Cas particuliers** (le graphe passe directement à `respond_node` avec un message explicatif) :

- modèle Ollama injoignable ou absent ;
- JSON toujours invalide après le nouvel essai : l'assistant demande de reformuler ;
- tâche introuvable ou ambiguë (« rapport » alors qu'il y a deux rapports) : l'assistant demande laquelle ;
- date manquante pour un report, ou préférences invalides (fin avant le début, plus de 16 h par jour) ;
- **surcharge** : `plan_node` ne bloque rien, il signale « il manque X h avant le … » et propose les tâches à décaler ; ces alertes sont stockées et affichées par l'interface.

**Pourquoi cette architecture.** Un petit modèle local (3 milliards de paramètres, sans GPU) se trompe sur les dates, les calculs et les faits. En lui confiant seulement la compréhension de la phrase, on obtient un système rapide (un appel par message), vérifiable (213 tests qui s'exécutent sans Ollama) et dont les réponses sur les tâches et le planning sont construites à partir de résultats réels (seule la conversation libre est rédigée par le modèle).

<details>
<summary>Code Mermaid du graphe (rendu automatiquement par GitHub)</summary>

```mermaid
flowchart TD
    M(["Message de l'utilisateur"]) --> U["understand_node<br/>le LLM produit un JSON<br/>validé par Pydantic"]
    U -->|add_tasks| A["add_tasks_node"]
    U -->|complete| C["complete_node"]
    U -->|postpone| PP["postpone_node"]
    U -->|set_preferences| PR["preferences_node"]
    U -->|plan| P["plan_node<br/>ordonnanceur"]
    U -->|show| S["show_node"]
    U -->|"chat ou erreur"| R["respond_node<br/>réponse construite par le code"]
    A --> P
    C --> P
    PP --> P
    PR --> P
    P --> R
    S --> R
    R --> F(["Réponse en français"])
    classDef llm fill:#E8EEF6,stroke:#1F3A5F,stroke-width:2px,color:#1A202C
    classDef code fill:#FFFFFF,stroke:#475569,color:#1A202C
    class U llm
    class A,C,PP,PR,P,S,R code
```

</details>

**State typé** (`src/assistant/state.py`) : `message`, `now`, `understanding` (modèle Pydantic), `facts` (résumé des résultats réels), `details` (texte complet), `direct_reply`, `reply`.

| Couche | Technologie |
|---|---|
| Orchestration | LangGraph (un `StateGraph`, arêtes conditionnelles) |
| LLM | LangChain + `langchain-ollama` (`ChatOllama`), modèle `qwen2.5:3b` par défaut |
| Validation | Pydantic v2 (sortie du LLM, nettoyage des valeurs douteuses) |
| Stockage | SQLite (un fichier local : tâches, planning, alertes, préférences) |
| Interface | Streamlit (chat + panneaux Tâches et Planning) et CLI |
| Export | iCalendar `.ics` écrit à la main (RFC 5545) |
| Tests | pytest + faux LLM (`FakeLLM`) |

### Choix de conception (et pourquoi)

Chacun vient d'une mesure faite pendant le développement.

| Constat avec `qwen2.5:3b` | Décision |
|---|---|
| « vendredi » devenait une date passée (15/12) | Le LLM **recopie** l'échéance telle qu'écrite (« vendredi », « 22 décembre »), un module Python (`dates.py`) la convertit. Une date passée est refusée → le LLM est relancé une fois avec l'erreur. |
| Réponse rédigée par le LLM : « Il reste 1 heure disponible… » (inventé) | La réponse est **construite par le code** à partir des résultats réels des outils. Le LLM n'écrit que pour la conversation libre (`chat`). L'option `LLM_REPLY=1` réactive la reformulation par le LLM, avec un garde-fou grossier : toute réponse contenant un chiffre absent des résultats est rejetée. |
| 53 s au premier message (2 appels LLM, JSON verbeux) | Prompt court, JSON sans clés vides, un seul appel LLM par message ; le modèle reste en mémoire (`keep_alive`). |
| Une tâche importante mais lointaine volait la place d'une tâche plus proche | L'ordonnanceur essaie **deux ordres** (par score de priorité, puis par échéance) et garde celui qui laisse le moins de travail non placé. Une surcharge signalée est donc réelle. |
| Un TP « normal » recevait l'importance 3 (le LLM recopie l'exemple du prompt) | L'importance est **déduite du texte de l'utilisateur** (`importance.py`) : « priorité haute », « important », « pas urgent », DS ou examen… dans la phrase de la tâche concernée. Le LLM n'est qu'un repli. |
| Tout le travail d'une tâche était placé le premier jour (4 h le vendredi pour un rendu le lundi) | Le travail est **réparti sur les jours disponibles** avant l'échéance ; le jour de l'échéance reste une marge. Si cela crée une surcharge que le remplissage compact évite, c'est le planning compact qui est retenu. |
| Alertes de surcharge perdues au rafraîchissement de la page | Elles sont stockées dans SQLite avec le planning. |

### L'ordonnanceur (`scheduler.py`, sans LLM)

1. **Score de priorité** = importance (1 à 3) + urgence (`4 / (1 + jours restants)`, 0 sans échéance).
2. Chaque tâche est **découpée en sessions de 30 à 90 min** (jamais de reste inférieur à 30 min) et **répartie sur les jours disponibles avant son échéance** (le jour de l'échéance sert de marge). Si la répartition ne suffit pas, les créneaux libres sont remplis directement.
3. Contraintes : heures de travail et durée max par jour configurables (dans le chat), pause déjeuner, 10 min de pause entre deux sessions, rien dans le passé.
4. Si une tâche ne rentre pas : « **impossible de tout finir avant le … : il manque X h** » + les tâches qu'on pourrait décaler, avec le temps libéré.

## 3. Étapes de réalisation

1. **Squelette et graphe en ligne de commande** : état, SQLite, ordonnanceur, `understand → add_tasks → plan → respond`, démo avec faux LLM.
2. **Correction après essais réels** : résolution des dates en code, réponse déterministe, prompt compact (voir tableau ci-dessus).
3. **Interface et replanification** : Streamlit, nœuds `complete` / `postpone` / `preferences`, export `.ics`, scénario d'exemple, stratégie « échéance d'abord ».
4. **Tests et documentation** : 213 tests pytest avec faux LLM, benchmark, ce README.

## 4. Installation et exécution (Windows 11, PowerShell, Python 3.13)

Prérequis : [Python 3.13](https://www.python.org/downloads/), [Ollama](https://ollama.com/download), Git.

```powershell
git clone https://github.com/azizhmani42/assistant-personnel.git
cd assistant-personnel

py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1          # si bloqué : Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt       # aucune compilation nécessaire

ollama pull qwen2.5:3b                # ~1,9 Go ; qwen2.5:1.5b est plus léger
Copy-Item .env.example .env           # réglages optionnels (modèle, heures de travail...)
```

| Action | Commande |
|---|---|
| Interface web (http://localhost:8501) | `streamlit run app.py` |
| Chat en ligne de commande | `python cli.py` |
| Démo **sans Ollama** (faux LLM) | `python cli.py --demo` |
| Charger le scénario d'exemple | `python cli.py --sample` |
| Effacer les données | `python cli.py --reset` |
| Tests (sans Ollama) | `python -m pytest` |
| Mesures de performance (met à jour ce README) | `python scripts/benchmark.py` |

Changer de modèle : `OLLAMA_MODEL=qwen2.5:1.5b` dans `.env`. Les données sont dans `data/assistant.db` (ignoré par Git).

### Exemples de phrases

- `J'ai un DS d'IoT le 22 décembre, un rapport à rendre vendredi (priorité haute, 4 h de travail) et je veux réviser le cloud 3 h cette semaine`
- `Ajoute aussi un TP de réseau pour demain, 2 h`
- `Montre-moi mon planning` · `Replanifie tout`
- `J'ai terminé le rapport` · `Reporte le TP à lundi`
- `Je veux travailler de 10h à 17h, 4 h max par jour`

## 5. Résultats

### Tests

`python -m pytest` → **213 tests passent** en moins d'une seconde, sans Ollama.

| Fichier | Tests | Ce qui est vérifié |
|---|---|---|
| `test_scheduler.py` | 134 | sessions de 30 à 90 min sur 114 durées, pas de chevauchement, rien dans le passé, heures de travail et pause déjeuner, max par jour, échéances respectées, temps conservé (placé + manquant = demandé), surcharge et heures manquantes, ordre « échéance d'abord » |
| `test_dates.py` | 22 | « vendredi », « demain », « 22 décembre », « dans 3 jours », « semaine prochaine »… |
| `test_state.py` | 10 | JSON tolérant (valeurs `"null"`, importance 5…), date passée refusée, sorties invalides |
| `test_importance.py` | 17 | importance déduite du texte (« priorité haute », « pas urgent », DS), mots communs entre deux tâches |
| `test_graph.py` | 25 | graphe de bout en bout avec faux LLM : ajout, doublons, complete / postpone / préférences, ambiguïtés, alertes, nouvel essai JSON, Ollama éteint, garde-fou |
| `test_ics_db.py` | 5 | validité du `.ics` (relu par un parseur indépendant), scénario, réinitialisation |

Exemple de détection de surcharge sur le scénario d'exemple (`python cli.py --sample`) :

```
/!\ Impossible de tout finir avant le sam. 19/12 pour « Préparation soutenance » : il manque 6 h.
    Vous pouvez décaler : « Inscription projet de fin d'études » (libère ~30 min), « Projet Data Analysis » (libère ~13 h 30).
```

### Temps de réponse

<!-- BENCH:START -->
Mesuré le 16/12/2026 sur Windows 11, Python 3.13.6, sans GPU.

- Ordonnanceur : **1.3 ms** en moyenne pour 11 tâches (36 sessions), moyenne de 200 calculs.

- LLM `qwen2.5:3b` : chargement du modèle (1er message) 33.6 s ; intention correcte pour **8/8** messages ; plus lent : 11.4 s.

| Message | Intention attendue | Intention détectée | Temps |
|---|---|---|---|
| J'ai un DS d'IoT le 22 décembre, un rapport à rendre vendr… | add_tasks | add_tasks | 11.4 s |
| Ajoute aussi un TP de réseau pour demain, 2 h | add_tasks | add_tasks | 3.5 s |
| Montre-moi mon planning | show | show | 1.3 s |
| Replanifie tout | plan | plan | 0.8 s |
| J'ai terminé le TP réseau | complete | complete | 1.3 s |
| Reporte le rapport à lundi | postpone | postpone | 1.9 s |
| Je veux travailler de 10h à 17h, 4 h max par jour | set_preferences | set_preferences | 4.6 s |
| Bonjour, que peux-tu faire ? | chat | chat | 6.5 s |

Dans l'interface Streamlit (navigateur ouvert en parallèle), l'ajout de deux tâches a pris 17,2 s et l'ajout d'une tâche 12,4 s : l'objectif de 15 s est tenu pour la plupart des messages, pas systématiquement pour les ajouts de plusieurs tâches.

Pour refaire les mesures : `python scripts/benchmark.py` (ce bloc est alors réécrit ; `--no-write` pour ne pas modifier le README).
<!-- BENCH:END -->

Le calcul du planning est négligeable : **le temps de réponse est dominé par le LLM**. Un message ordinaire n'utilise le modèle qu'une fois (compréhension) ; seul un message de conversation libre (`chat`) l'appelle une seconde fois pour rédiger la réponse.

## 6. Captures d'écran

| | |
|---|---|
| ![Interface](docs/screenshots/01-interface.png) | ![Planning](docs/screenshots/02-planning.png) |
| *Interface : indicateurs, discussion, planning* | *Planning réparti sur plusieurs jours avant l'échéance* |
| ![Chat](docs/screenshots/03-chat.png) | ![Surcharge](docs/screenshots/04-surcharge.png) |
| *Conversation : ajout, tâche terminée, affichage du planning* | *Scénario d'exemple : alerte de surcharge et tâches à décaler* |
| ![Export](docs/screenshots/05-export-ics.png) | |
| *Planning exporté (.ics) ouvert dans Outlook* | |

## 7. Limites et pistes d'amélioration

**Limites**

- **Vitesse** : sur CPU seul, un message qui ajoute plusieurs tâches peut dépasser 15 s (jusqu'à 17 s mesurés) ; le premier message après 30 min d'inactivité recharge le modèle (~30 s). `qwen2.5:1.5b` est plus rapide mais n'a pas été évalué.
- **Petit modèle** : titres de tâches parfois reformulés, importance oubliée, intention parfois mal classée. Le code répare ce qu'il peut (valeurs douteuses, dates, nouvel essai si JSON invalide) mais ne détecte pas une erreur de sens.
- Le garde-fou de la réponse rédigée par le LLM (option `LLM_REPLY=1`) est **grossier** : il compare seulement les chiffres.
- Pas de suivi de l'avancement partiel : une tâche est « à faire » ou « faite » ; le planning est recalculé à partir de l'instant présent.
- Aucun créneau occupé n'est lu depuis un agenda : le planning ignore vos cours et rendez-vous. Les week-ends sont des jours de travail.
- L'export `.ics` utilise des heures sans fuseau (interprétées dans le fuseau de l'agenda) ; ce n'est pas une synchronisation.
- Réimporter un `.ics` ajoute des événements sans supprimer les anciens : après une replanification, supprimez les anciennes sessions (ou utilisez un calendrier dédié).
- Un seul utilisateur, pas d'authentification ; l'historique du chat n'est pas conservé (les tâches, le planning et les alertes le sont).

**Pistes**

- **Synchronisation Google Calendar** (API + OAuth) : lire les créneaux occupés avant de planifier, puis écrire les sessions.
- **Modèle plus gros** (`qwen2.5:7b`) sur une machine plus puissante : meilleure compréhension, réponses rédigées sans risque d'invention à vérifier.
- Suivi du temps réellement passé, rappels, détection de doublons approximatifs, jours de repos configurables, historique de conversation persistant, interface vocale.

## 8. Structure du dépôt

```
assistant-personnel/
├── app.py                      interface Streamlit
├── cli.py                      chat en ligne de commande, démo, scénario d'exemple
├── src/assistant/
│   ├── config.py               réglages (.env)
│   ├── state.py                State du graphe + modèles Pydantic
│   ├── graph.py                assemblage du graphe LangGraph
│   ├── nodes.py                nœuds (understand, outils, respond) et routage
│   ├── scheduler.py            ordonnanceur déterministe
│   ├── dates.py                dates françaises -> vraies dates
│   ├── importance.py           importance déduite du texte de l'utilisateur
│   ├── db.py                   SQLite
│   ├── ics.py                  export iCalendar
│   ├── prompts.py              prompts en français
│   └── fake_llm.py             faux LLM (démo et tests)
├── tests/                      213 tests pytest
├── scripts/benchmark.py        mesures et mise à jour du README
├── data/sample/scenario.json   semestre d'examens et de rendus
├── docs/                       schéma d'architecture (architecture.png) et captures (screenshots/)
├── requirements.txt  .env.example  pytest.ini  .gitignore
```
