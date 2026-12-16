"""
bench_llm_fr.py - small French knowledge/language/logic probe for one LLM .hef.

Usage: python bench_llm_fr.py <hef>
The speed figures of bench_llm.py say nothing about answer quality, and a French user cares
about French. Each question is a multiple-choice item asked in French; the model must answer
with a letter, so answers are scored mechanically (no judge model). 34 home-made items: the
score is indicative (one item is worth about 3 points), meant to rank the models on this card,
not to compare with published benchmarks. Results go to bench/results/fr_<name>.json.
"""
import argparse
import re
import time
from pathlib import Path

import bench_common as bc

parser = argparse.ArgumentParser()
parser.add_argument("hef")
args = parser.parse_args()
hef = str(Path(args.hef).resolve())
name = Path(hef).stem

# (category, question, [A, B, C, D], correct index)
QUESTIONS = [
    ("culture", "Quelle est la capitale de l'Australie ?", ["Sydney", "Canberra", "Melbourne", "Perth"], 1),
    ("culture", "Qui a écrit le roman « L'Étranger » ?", ["Albert Camus", "Jean-Paul Sartre", "André Gide", "Marcel Proust"], 0),
    ("culture", "En quelle année le mur de Berlin est-il tombé ?", ["1985", "1987", "1989", "1991"], 2),
    ("culture", "Quel est le plus long fleuve de France ?", ["La Loire", "Le Rhône", "La Seine", "La Garonne"], 0),
    ("culture", "Combien de planètes compte le système solaire ?", ["7", "8", "9", "10"], 1),
    ("culture", "Qui a peint « La Nuit étoilée » ?", ["Claude Monet", "Edgar Degas", "Pablo Picasso", "Vincent van Gogh"], 3),
    ("culture", "Quel pays d'Europe (hors Russie) a la plus grande population ?", ["La France", "L'Allemagne", "L'Italie", "L'Espagne"], 1),
    ("culture", "Quelle est la monnaie du Japon ?", ["Le won", "Le yuan", "Le yen", "Le baht"], 2),
    ("culture", "Qui a développé la théorie de la relativité ?", ["Isaac Newton", "Albert Einstein", "Niels Bohr", "Galilée"], 1),
    ("culture", "Quel océan borde la côte ouest du Portugal ?", ["L'océan Atlantique", "L'océan Pacifique", "L'océan Indien", "L'océan Arctique"], 0),
    ("langue", "Quelle phrase est correctement orthographiée ?", ["Ils sont allés au marché.", "Ils sons allés au marché.", "Ils sont allez au marché.", "Ils son allés au marché."], 0),
    ("langue", "Complétez : « Il faut qu'il ___ vite. »", ["vient", "vienne", "viendra", "venait"], 1),
    ("langue", "Quel mot est un synonyme de « rapide » ?", ["lent", "vif", "lourd", "triste"], 1),
    ("langue", "Complétez : « Les livres que j'___ lus. »", ["ai", "a", "as", "ont"], 0),
    ("langue", "Quel mot prend un accent circonflexe ?", ["chaine", "forêt", "ecran", "hotel"], 1),
    ("langue", "Quelle phrase est au passé composé ?", ["Je mangeais.", "J'ai mangé.", "Je mangerai.", "Je mangerais."], 1),
    ("langue", "Quel est le pluriel de « cheval » ?", ["chevals", "chevaux", "chevales", "chevauxs"], 1),
    ("langue", "Quel mot est un antonyme de « ancien » ?", ["vieux", "récent", "passé", "âgé"], 1),
    ("langue", "Complétez : « Elle habite ___ Portugal. »", ["au", "en", "aux", "à le"], 0),
    ("langue", "Quelle est la bonne forme ?", ["Les enfants jouent dehors.", "Les enfants joue dehors.", "Les enfant jouent dehors.", "Les enfants joues dehors."], 0),
    ("logique", "Un train part à 14 h 35 et roule 2 h 50. À quelle heure arrive-t-il ?", ["16 h 25", "17 h 25", "17 h 35", "16 h 85"], 1),
    ("logique", "Quel nombre continue la suite 2, 4, 8, 16, ... ?", ["20", "24", "32", "30"], 2),
    ("logique", "Tous les chats sont des mammifères. Félix est un chat. Donc :", ["Félix est un mammifère.", "Félix est un chien.", "Tous les mammifères sont des chats.", "On ne peut rien conclure."], 0),
    ("logique", "Combien font 15 % de 200 ?", ["15", "20", "30", "45"], 2),
    ("logique", "Pierre est plus grand que Paul. Paul est plus grand que Jacques. Qui est le plus petit ?", ["Pierre", "Paul", "Jacques", "Impossible à savoir"], 2),
    ("logique", "Une pomme coûte 0,80 €. Combien coûtent 3 pommes ?", ["2,40 €", "2,20 €", "2,60 €", "3,20 €"], 0),
    ("logique", "Si aujourd'hui est mardi, quel jour serons-nous après 3 jours ?", ["Vendredi", "Jeudi", "Samedi", "Mercredi"], 0),
    ("logique", "Sur 10 pièces, 3 sont usées. Combien sont en bon état ?", ["3", "5", "7", "10"], 2),
    ("lecture", "« Marie a acheté trois pommes et deux poires. » Combien de fruits a-t-elle achetés ?", ["3", "2", "5", "6"], 2),
    ("lecture", "Dans « Le renard roux traverse le champ », qui traverse le champ ?", ["Le champ", "Le renard", "Personne", "Le renard roux"], 1),
    ("lecture", "« Luc est parti avant Nina, mais après Sam. » Qui est parti en dernier ?", ["Luc", "Nina", "Sam", "Impossible à savoir"], 1),
    ("lecture", "Quel est le sujet principal de « Les abeilles pollinisent les fleurs et produisent du miel. » ?", ["La cuisine", "Les abeilles", "Les fleurs", "Le miel"], 1),
    ("lecture", "Quel mot est un synonyme de « navire » ?", ["Bateau", "Maison", "Voiture", "Avion"], 0),
    ("lecture", "« Il pleut depuis ce matin. » Quelle phrase résume le mieux la situation ?", ["Le temps est sec.", "Il fait beau.", "Le temps est pluvieux.", "Il neige."], 2),
]
LETTERS = "ABCD"
SAMPLE_PROMPT = "Présente-toi en une phrase, en français."


def user_msg(text):
    # same template rule as bench_llm.py: Llama wants a plain string content
    content = text if "llama" in name.lower() else [{"type": "text", "text": text}]
    return [{"role": "user", "content": content}]


def ask(llm, text, max_tokens):
    llm.clear_context()
    out = []
    t = time.perf_counter()
    with llm.generate(prompt=user_msg(text), max_generated_tokens=max_tokens, do_sample=False) as gen:
        for tok in gen:
            out.append(tok)
    return "".join(out), time.perf_counter() - t


def pick_letter(text):
    cleaned = re.sub(r"<\|[^|]*\|>|\*+", "", text).strip()
    m = re.search(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", cleaned)
    return m.group(1) if m else None


try:
    from hailo_platform.genai import LLM

    t0 = time.perf_counter()
    llm = LLM(bc.get_vdevice(), hef)
    load_s = time.perf_counter() - t0

    rows = []
    for cat, q, choices, ok in QUESTIONS:
        text = "Question : " + q + "\n" + "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(choices)) \
            + "\nRéponds uniquement par la lettre de la bonne réponse."
        answer, dt = ask(llm, text, 8)
        letter = pick_letter(answer)
        rows.append({"category": cat, "question": q, "answer": letter, "raw": answer.strip()[:60],
                     "expected": LETTERS[ok], "ok": letter == LETTERS[ok], "s": round(dt, 2)})
    score = sum(r["ok"] for r in rows) / len(rows)
    by_cat = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], [0, 0])
        c[0] += r["ok"]
        c[1] += 1
    print(f"{name}: français {score:.0%} ({sum(r['ok'] for r in rows)}/{len(rows)}) | "
          + " | ".join(f"{k} {v[0]}/{v[1]}" for k, v in by_cat.items()), flush=True)
    sample, dt = ask(llm, SAMPLE_PROMPT, 60)
    print(f"{name}: échantillon : {sample.strip()[:200]}", flush=True)
    bc.save(f"fr_{name}", [{
        "model": name, "status": "ok", "load_s": load_s, "score": score,
        "by_category": {k: v[0] / v[1] for k, v in by_cat.items()},
        "details": rows, "sample": sample.strip(), "sample_s": round(dt, 2),
    }])
    bc.exit_now(0)
except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    bc.fail("fr", hef, e)
    bc.exit_now(1)
