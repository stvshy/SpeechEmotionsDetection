import os
import csv
import time
import ctypes
import platform
import numpy as np
import librosa
import Vokaturi
from transformers import pipeline

# --- KONFIGURACJA ---
PLIKI_DO_ANALIZY = [
    "test_zlosc.wav",
    "test_radosc.wav",
    "test_strach.wav",
    "test_smutek.wav",
    "test_neutralny.wav",
    "test_obrzydzenie.wav",
    "test_zaskoczenie.wav",
    "EB0_anger_1.wav",
    "EB0_fear_20.wav",
    "EB0_neutral_13.wav",
    "EB0_anger_1.wav",
    "EB0_happiness_52.wav",
    "IC0_surprised_14.wav"
]

NAZWA_CSV = "wyniki_porownanie.csv"

# --- 1. ŁADOWANIE MODELU HUGGING FACE (Raz na początku) ---
print("⏳ Ładowanie modelu Hugging Face (SUPERB)...")
try:
    hf_classifier = pipeline("audio-classification", model="superb/wav2vec2-base-superb-er")
    print("✅ Model HF gotowy.")
except Exception as e:
    print(f"❌ Błąd HF: {e}")
    exit()

# --- 2. ŁADOWANIE VOKATURI (Raz na początku) ---
print("⏳ Ładowanie biblioteki OpenVokaturi...")
script_dir = os.path.dirname(os.path.abspath(__file__))
if platform.architecture()[0] == '64bit':
    dll_path = os.path.join(script_dir, "OpenVokaturi-4-0-win64.dll")
else:
    dll_path = os.path.join(script_dir, "OpenVokaturi-4-0-win32.dll")

if os.path.exists(dll_path):
    try:
        Vokaturi.load(dll_path)
        print(f"✅ Vokaturi gotowe ({Vokaturi.versionAndLicense()}).")
    except Exception as e:
        print(f"❌ Błąd DLL: {e}")
        exit()
else:
    print(f"❌ Brak pliku DLL: {dll_path}")
    exit()


# --- FUNKCJE ANALIZUJĄCE ---

def get_hf_results(file_path):
    """Zwraca słownik z wynikami procentowymi i czasem dla HF"""
    results = {
        "HF_Neutralny": 0.0,
        "HF_Radość": 0.0,
        "HF_Złość": 0.0,
        "HF_Smutek": 0.0,
        "HF_Strach": 0.0,
        "HF_Werdykt": "Błąd",
        "HF_Czas": 0.0  # Nowe pole
    }

    try:
        # START POMIARU CZASU
        start_time = time.time()

        # Analiza
        outputs = hf_classifier(file_path, top_k=None)

        # KONIEC POMIARU CZASU
        duration = time.time() - start_time
        results["HF_Czas"] = round(duration, 4)

        # Mapowanie
        mapa = {"neu": "HF_Neutralny", "hap": "HF_Radość", "ang": "HF_Złość", "sad": "HF_Smutek"}

        for item in outputs:
            key = mapa.get(item['label'])
            if key:
                results[key] = round(item['score'] * 100, 2)

        # Werdykt
        top_label = outputs[0]['label']
        pl_werdykt = {
            "neu": "Neutralny", "hap": "Radość", "ang": "Złość", "sad": "Smutek"
        }.get(top_label, top_label)

        results["HF_Werdykt"] = pl_werdykt

    except Exception as e:
        print(f"  ⚠️ Błąd HF przy pliku {file_path}: {e}")

    return results


def get_vokaturi_results(file_path):
    """Zwraca słownik z wynikami i czasem dla Vokaturi"""
    results = {
        "Vok_Neutralny": 0.0,
        "Vok_Radość": 0.0,
        "Vok_Złość": 0.0,
        "Vok_Smutek": 0.0,
        "Vok_Strach": 0.0,
        "Vok_Werdykt": "Błąd/Cisza",
        "Vok_Czas": 0.0  # Nowe pole
    }

    try:
        # START POMIARU CZASU (wliczamy librosa, bo to część procesu przygotowania)
        start_time = time.time()

        audio_data, sample_rate = librosa.load(file_path, sr=44100, mono=True)
        audio_data = audio_data.astype(np.float32)
        buffer_length = len(audio_data)

        c_buffer = Vokaturi.float32array(buffer_length)
        c_buffer[0:buffer_length] = audio_data[:]

        voice = Vokaturi.Voice(sample_rate, buffer_length, 0)
        voice.fill_float32array(buffer_length, c_buffer)

        qual = Vokaturi.Quality()
        probs = Vokaturi.EmotionProbabilities()
        voice.extract(qual, probs)

        # KONIEC POMIARU CZASU
        duration = time.time() - start_time
        results["Vok_Czas"] = round(duration, 4)

        if qual.valid:
            results["Vok_Neutralny"] = round(probs.neutrality * 100, 2)
            results["Vok_Radość"] = round(probs.happiness * 100, 2)
            results["Vok_Złość"] = round(probs.anger * 100, 2)
            results["Vok_Smutek"] = round(probs.sadness * 100, 2)
            results["Vok_Strach"] = round(probs.fear * 100, 2)

            temp_dict = {
                "Neutralny": probs.neutrality,
                "Radość": probs.happiness,
                "Złość": probs.anger,
                "Smutek": probs.sadness,
                "Strach": probs.fear
            }
            results["Vok_Werdykt"] = max(temp_dict, key=temp_dict.get)

        voice.destroy()

    except Exception as e:
        print(f"  ⚠️ Błąd Vokaturi przy pliku {file_path}: {e}")

    return results


# --- GŁÓWNA PĘTLA ---

print(f"\n🚀 Rozpoczynam analizę {len(PLIKI_DO_ANALIZY)} plików...")

dane_do_zapisu = []

for plik in PLIKI_DO_ANALIZY:
    if not os.path.exists(plik):
        print(f"❌ Plik nie istnieje: {plik}")
        continue

    print(f"➡️ Przetwarzanie: {plik}")

    res_hf = get_hf_results(plik)
    res_vok = get_vokaturi_results(plik)

    wiersz = {
        "Nazwa Pliku": plik,
        # Sekcja HF
        "HF_Werdykt": res_hf["HF_Werdykt"],
        "HF_Czas [s]": res_hf["HF_Czas"],  # <--- DODANE
        "HF_Złość": res_hf["HF_Złość"],
        "HF_Radość": res_hf["HF_Radość"],
        "HF_Smutek": res_hf["HF_Smutek"],
        "HF_Neutralny": res_hf["HF_Neutralny"],
        "HF_Strach": "BRAK (0%)",
        # Sekcja Vokaturi
        "Vok_Werdykt": res_vok["Vok_Werdykt"],
        "Vok_Czas [s]": res_vok["Vok_Czas"],  # <--- DODANE
        "Vok_Złość": res_vok["Vok_Złość"],
        "Vok_Radość": res_vok["Vok_Radość"],
        "Vok_Smutek": res_vok["Vok_Smutek"],
        "Vok_Neutralny": res_vok["Vok_Neutralny"],
        "Vok_Strach": res_vok["Vok_Strach"]
    }

    dane_do_zapisu.append(wiersz)

# --- ZAPIS DO CSV ---

naglowki = [
    "Nazwa Pliku",
    "HF_Werdykt", "HF_Czas [s]", "HF_Złość", "HF_Radość", "HF_Smutek", "HF_Neutralny", "HF_Strach",
    "Vok_Werdykt", "Vok_Czas [s]", "Vok_Złość", "Vok_Radość", "Vok_Smutek", "Vok_Neutralny", "Vok_Strach"
]

try:
    with open(NAZWA_CSV, mode='w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=naglowki)
        writer.writeheader()
        writer.writerows(dane_do_zapisu)
    print(f"\n✅ ZAKOŃCZONO! Wyniki zapisano w pliku: {NAZWA_CSV}")
except Exception as e:
    print(f"\n❌ Błąd zapisu pliku CSV: {e}")