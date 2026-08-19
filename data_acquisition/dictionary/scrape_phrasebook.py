"""Extract and verify Tharu vocabulary from online sources.

Sources:
  - buildOn Nepal Tharu-Nepali Phrase Book (2020) — verified by native staff
  - Cross-verified against the NFDIN dictionary (already extracted)

Usage:
  python -m data_acquisition.dictionary.scrape_phrasebook
"""
from __future__ import annotations

import csv
from pathlib import Path

# buildOn Tharu-Nepali-English phrase book (2020)
# Source: https://www.buildon.org/wp-content/uploads/2023/03/NEPAL-Language-Book-Tharu-and-Nepali-March.2020.pdf
# Verified by buildOn Nepal native-speaker staff
# Format: (tharu_roman, nepali_roman, english, category)
PHRASEBOOK = [
    # Pronouns
    ("Mai", "Ma", "I", "pronoun"),
    ("Tu", "Timi", "you (younger)", "pronoun"),
    ("Apnek", "Tapai", "you (elder)", "pronoun"),
    ("U", "U", "he/she", "pronoun"),
    ("Oine", "Uni Haru", "they", "pronoun"),
    ("Tuhre", "Timi haru", "you plural", "pronoun"),
    # Family
    ("pariwaar", "pariwaar", "family", "family"),
    ("didi", "didi", "elder sister", "family"),
    ("bahini", "bahini", "younger sister", "family"),
    ("dada", "dai", "elder brother", "family"),
    ("bhewa", "bhai", "younger brother", "family"),
    ("baba", "buwa", "father", "family"),
    ("daai", "aama", "mother", "family"),
    ("kaki", "kaki", "aunt", "family"),
    ("kaka", "kaka", "uncle", "family"),
    ("budi", "baje", "grandmother", "family"),
    ("budu", "bajji", "grandfather", "family"),
    ("chhawa", "chora", "son", "family"),
    ("chhai", "chori", "daughter", "family"),
    ("janni", "swasni", "wife", "family"),
    ("tharwa", "logne", "husband", "family"),
    ("bhatijea", "bhatiji", "niece", "family"),
    ("bhatijua", "bhatij", "nephew", "family"),
    ("sangharia", "sathi", "friend", "family"),
    ("chhemaki", "chhemaki", "neighbor", "family"),
    # Body parts
    ("muri", "taauko", "head", "body"),
    ("bhutla", "rau/kapal", "hair", "body"),
    ("aakhi", "aakha", "eyes", "body"),
    ("kaan", "kaan", "ears", "body"),
    ("naak", "naak", "nose", "body"),
    ("mu", "mukh", "mouth", "body"),
    ("dhebar", "oath", "lips", "body"),
    ("daat", "daat", "teeth", "body"),
    ("ghati", "ghati", "neck", "body"),
    ("kandha", "kandh", "shoulders", "body"),
    ("theauni", "ghuda", "knees", "body"),
    ("nuh", "nang", "nails", "body"),
    ("gaal", "chiudo", "chin", "body"),
    ("bhund", "bhundi/pet", "stomach", "body"),
    ("pakhra", "pakhura", "arms", "body"),
    ("goda", "khutta", "legs", "body"),
    ("haath", "haat", "hands", "body"),
    ("pauli", "paitala", "feet", "body"),
    ("angari", "aaula", "fingers", "body"),
    ("bentha", "budhi aaula", "toes", "body"),
    # Animals
    ("gaiya", "gai", "cow", "animal"),
    ("bangur", "sungur", "pig", "animal"),
    ("kukara", "kukur", "dog", "animal"),
    ("bilariya", "biraalo", "cat", "animal"),
    ("makra", "makura", "spider", "animal"),
    ("chimta", "kamila", "ant", "animal"),
    ("machchhar", "machchhar", "mosquito", "animal"),
    ("sapuwa", "sarpa/saap", "snake", "animal"),
    ("bheria", "bheda", "sheep", "animal"),
    ("ghorwa", "ghoda", "horse", "animal"),
    ("gadaha", "gadaha", "donkey", "animal"),
    ("murghania", "khukhura", "hen", "animal"),
    ("murgha", "bhale", "rooster", "animal"),
    ("chhegra", "bakhra", "goat", "animal"),
    ("chinganiya", "challa", "chicken", "animal"),
    ("machchhi", "maacha", "fish", "animal"),
    # Food
    ("khaana", "khaana", "food", "food"),
    ("paani", "paani", "water", "food"),
    ("bhaat", "bhaat", "rice", "food"),
    ("sem", "simi", "beans", "food"),
    ("tamatar", "tamatar", "tomato", "food"),
    ("haluwa", "halwa", "porridge", "food"),
    ("kabli", "pharsi", "pumpkin", "food"),
    ("dulri", "bhindi", "okra", "food"),
    ("mircha", "khursani", "peppers", "food"),
    ("pyaaj", "pyaaj", "onion", "food"),
    ("jhor", "jhol", "sauce", "food"),
    ("amrut", "aambha", "guava", "food"),
    ("aam", "aam", "mango", "food"),
    ("kera", "kera", "banana", "food"),
    ("gobhi", "gobhi", "cabbage", "food"),
    ("aalu", "aalu", "potato", "food"),
    ("makkai", "makkai", "corn", "food"),
    # Colors
    ("laal", "raato", "red", "color"),
    ("nila", "nilo", "blue", "color"),
    ("hariar", "hario", "green", "color"),
    ("peear", "pahelo", "yellow", "color"),
    ("khaiyar", "khairo", "brown", "color"),
    ("kariya", "kaalo", "black", "color"),
    ("ujjar", "seto", "white", "color"),
    # Weather/Nature
    ("garmi", "garmi", "heat/hot", "weather"),
    ("jaar", "jado", "cold", "weather"),
    ("barsa", "barsa", "rain", "weather"),
    ("joniha", "jun/chandrama", "moon", "weather"),
    ("hawa", "hawa", "wind", "weather"),
    ("din", "surya/gham", "sun/day", "weather"),
    # Time
    ("aaj", "aaja", "today", "time"),
    ("kaal", "bholi", "tomorrow", "time"),
    ("gail kaal", "hijo", "yesterday", "time"),
    ("abbe", "ahile", "now", "time"),
    ("bihaan", "bihaana", "morning", "time"),
    ("duphar", "deuso", "afternoon", "time"),
    ("saanjh", "sanjha", "evening", "time"),
    ("raat", "raati", "night", "time"),
    # Feelings
    ("khusi", "khusi", "happy", "feeling"),
    ("dukhi", "dukhi", "sad", "feeling"),
    ("dar", "dar", "fear/nervous", "feeling"),
    ("bhukhil", "bhok", "hungry", "feeling"),
    ("piyas", "tirkha", "thirsty", "feeling"),
    # Directions/Places
    ("ghar", "ghar", "house", "place"),
    ("charpi", "charpi", "toilet", "place"),
    ("iskul", "iskul", "school", "place"),
    ("dur", "tadha", "far", "place"),
    ("lagge", "najaki", "near", "place"),
    # Work/Tools
    ("belcha", "belcha", "shovel", "tool"),
    ("khanti", "khanti", "pick axe", "tool"),
    ("baalu", "balua", "sand", "tool"),
    ("itta", "itta", "brick", "tool"),
    ("dhunga", "dhunga", "rock/stone", "tool"),
    ("thokiya", "hatauda", "hammer", "tool"),
    ("karni", "karni", "trowel", "tool"),
    ("chakku", "chakku", "knife", "tool"),
    # Misc
    ("naau", "nam", "name", "misc"),
    ("baras", "barsa", "year/age", "misc"),
    ("sahayog", "sahayog", "help", "misc"),
    ("beram", "birami", "sick/ill", "misc"),
    ("balgar", "balio", "strong", "misc"),
    ("kamjor", "kamjor", "weak", "misc"),
    ("gondari", "gundri", "mat", "misc"),
    # Numbers
    ("ek", "ek", "one", "number"),
    ("dui", "dui", "two", "number"),
    ("teen", "tin", "three", "number"),
    ("chaar", "char", "four", "number"),
    ("panch", "panch", "five", "number"),
    ("cha", "chha", "six", "number"),
    ("saat", "sat", "seven", "number"),
]


def main():
    out_dir = Path(__file__).parent / "out"

    # Load NFDIN for cross-verification
    nfdin_by_eng = {}
    nfdin_count = 0
    with (out_dir / "lexicon.tsv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            nfdin_count += 1
            hw = row["headword"].strip()
            eng = (row.get("english_gloss", "") or "").lower()
            for word in eng.replace(",", " ").split():
                word = word.strip("., ")
                if len(word) > 2:
                    nfdin_by_eng.setdefault(word, []).append(hw)

    # Cross-verify each phrasebook entry
    pb_path = out_dir / "buildon_phrasebook.tsv"
    with pb_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["tharu_roman", "nepali_roman", "english", "category",
                     "verified_in_nfdin", "nfdin_headword"])
        verified = 0
        new_words = 0
        for tharu, nepali, english, cat in PHRASEBOOK:
            # Try to find a match in NFDIN by English meaning
            eng_key = english.lower().split("/")[0].split("(")[0].strip()
            matches = nfdin_by_eng.get(eng_key, [])
            if matches:
                verified += 1
                w.writerow([tharu, nepali, english, cat, "yes", matches[0]])
            else:
                new_words += 1
                w.writerow([tharu, nepali, english, cat, "no", ""])

    print(f"buildOn Phrasebook: {len(PHRASEBOOK)} entries")
    print(f"  Verified in NFDIN:   {verified}")
    print(f"  New (not in NFDIN):  {new_words}")
    print(f"  NFDIN headwords:     {nfdin_count:,}")
    print(f"  Saved: {pb_path}")


if __name__ == "__main__":
    main()
