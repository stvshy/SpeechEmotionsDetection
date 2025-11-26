import time
from transformers import pipeline

# 1. Konfiguracja
# Mapa tłumaczeń dla modelu SUPERB (zwraca skróty: neu, hap, ang, sad)
EMOTION_MAP = {
    "neutrality": "😐 Neutralny",
    "happiness":  "😄 Radość",
    "anger":      "😡 Złość",
    "sadness":    "😢 Smutek",
    "fear":       "😨 Strach"
}


def analyze_huggingface_full(file_path):
    print(f"--- Analiza Hugging Face (SUPERB) ---")
    print(f"Plik: {file_path}")

    # 2. Ładowanie modelu
    # top_k=None sprawia, że dostajemy pełną listę, a nie tylko zwycięzcę
    try:
        classifier = pipeline(
            "audio-classification",
            model="superb/wav2vec2-base-superb-er"
        )
    except Exception as e:
        print(f"Błąd modelu: {e}")
        return

    # 3. Analiza
    start_time = time.time()
    outputs = classifier(file_path, top_k=None)
    duration = time.time() - start_time

    # 4. Wyświetlanie wyników (Tabela procentowa)
    print(f"\n{'=' * 40}")
    print(f"WYNIK HUGGING FACE (AI)")
    print(f"{'=' * 40}")

    # Sortowanie wyników (choć pipeline zazwyczaj już zwraca posortowane)
    # outputs to lista słowników [{'score': 0.9, 'label': 'ang'}, ...]

    for item in outputs:
        raw_label = item['label']
        score = item['score']

        # Tłumaczenie etykiety
        pl_label = EMOTION_MAP.get(raw_label, raw_label)

        # Formatowanie: Nazwa do lewej (<15), Procenty z 1 miejscem po przecinku
        print(f"{pl_label:<15} | {score * 100:.1f}%")

    print("-" * 40)

    # Werdykt (pierwszy element listy to najwyższy wynik)
    winner_label = outputs[0]['label']
    winner_pl = EMOTION_MAP.get(winner_label, winner_label)

    print(f"WERDYKT: {winner_pl}")
    print(f"Czas analizy: {duration:.2f}s")
    print(f"{'=' * 40}\n")


# --- URUCHOMIENIE ---
if __name__ == "__main__":
    analyze_huggingface_full("test_zlosc.wav")
    analyze_huggingface_full("test_radosc.wav")