import sys
import os
import Vokaturi
import platform
import numpy as np
import librosa  # <--- Używamy tego zamiast scipy, bo jest mądrzejsze


def analyze_vokaturi_v4_robust(file_path):
    print("--- Analiza OpenVokaturi (v4.0) + Librosa ---")

    # 1. Ładowanie DLL
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if platform.architecture()[0] == '64bit':
        dll_filename = "OpenVokaturi-4-0-win64.dll"
    else:
        dll_filename = "OpenVokaturi-4-0-win32.dll"

    dll_path = os.path.join(script_dir, dll_filename)

    if not os.path.exists(dll_path):
        print(f"❌ Brak pliku DLL: {dll_filename}")
        return

    try:
        Vokaturi.load(dll_path)
        print(f"✅ Biblioteka załadowana: {Vokaturi.versionAndLicense()}")
    except Exception as e:
        print(f"❌ Błąd DLL: {e}")
        return

    # 2. Wczytywanie Audio przez LIBROSA (To naprawi problem z jakością)
    print(f"Wczytywanie pliku: {file_path}...")
    try:
        # sr=44100 - Vokaturi najlepiej działa na tej częstotliwości
        # mono=True - wymusza jeden kanał
        # Librosa automatycznie normalizuje dźwięk do zakresu -1.0 do 1.0 (float)
        audio_data, sample_rate = librosa.load(file_path, sr=44100, mono=True)
    except Exception as e:
        print(f"❌ Błąd wczytywania audio: {e}")
        return

    # Upewniamy się, że typ danych to float32 (wymagany przez C++)
    audio_data = audio_data.astype(np.float32)
    buffer_length = len(audio_data)

    print(f"Przetwarzanie {buffer_length} próbek ({buffer_length / sample_rate:.2f}s)...")

    # 3. Tworzenie bufora Vokaturi
    c_buffer = Vokaturi.float32array(buffer_length)
    c_buffer[0:buffer_length] = audio_data[:]

    # 4. Tworzenie Głosu
    voice = Vokaturi.Voice(sample_rate, buffer_length, 0)

    # 5. Wypełnianie
    voice.fill_float32array(buffer_length, c_buffer)

    # 6. Ekstrakcja
    quality = Vokaturi.Quality()
    emotionProbabilities = Vokaturi.EmotionProbabilities()
    voice.extract(quality, emotionProbabilities)

    # 7. Wyniki
    if quality.valid:
        print(f"\n{'=' * 40}")
        print("WYNIK VOKATURI")
        print(f"{'=' * 40}")

        emotions = {
            "😐 Neutralny": emotionProbabilities.neutrality,
            "😄 Radość": emotionProbabilities.happiness,
            "😢 Smutek": emotionProbabilities.sadness,
            "😡 Złość": emotionProbabilities.anger,
            "😨 Strach": emotionProbabilities.fear
        }

        sorted_emotions = sorted(emotions.items(), key=lambda item: item[1], reverse=True)
        for label, score in sorted_emotions:
            print(f"{label:<15} | {score * 100:.1f}%")

        print("-" * 40)
        print(f"WERDYKT: {sorted_emotions[0][0]}")
        print(f"{'=' * 40}\n")
    else:
        print(f"\n❌ OpenVokaturi nie wykryło głosu.")
        print("Możliwe przyczyny:")
        print("1. Nagranie jest za ciche (Librosa powinna to naprawić).")
        print("2. Nagranie zawiera sam szum.")
        print("3. Darmowa wersja OpenVokaturi jest mniej czuła niż płatna.")

    voice.destroy()


if __name__ == "__main__":
    analyze_vokaturi_v4_robust("test_radosc.wav")