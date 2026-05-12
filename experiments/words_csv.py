import os
import csv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TXT_DIR = os.path.join(BASE_DIR, "data", "lines", "txt")
OUTPUT_CSV = os.path.join(BASE_DIR, "data", "lines", "words.csv")

rows = []

for txt_file in sorted(os.listdir(TXT_DIR)):
    if txt_file.endswith(".txt"):
        txt_path = os.path.join(TXT_DIR, txt_file)

        with open(txt_path, "r", encoding="utf-8") as f:
            line_text = f.read().strip()

        # 👇 dodajemy _norm do nazwy
        base_name = txt_file.replace(".txt", "") + "_norm"

        words = line_text.split()

        for i, word in enumerate(words):
            word_id = f"{base_name}_word_{i:03d}.png"

            rows.append([
                word_id,
                word
            ])

with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, delimiter=";")
    writer.writerow(["word_image", "transcription"])
    writer.writerows(rows)

print(f"✅ Word-level CSV wygenerowany: {OUTPUT_CSV}")