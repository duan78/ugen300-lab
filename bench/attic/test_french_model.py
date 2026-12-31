
import sys
import os
sys.path.insert(0, '/home/mini/ugen300-lab/bench')

# Importer les modules nécessaires
from hailo_platform.genai import Speech2Text
import bench_common as bc
import numpy as np
from scipy.io import wavfile
import time

def test_french_model():
    """Tester le modèle français sur un fichier audio français"""
    
    print("Test du modèle whisper_small_fr_npu sur fichier audio français")
    
    try:
        # Charger le modèle
        vdevice = bc.get_vdevice()
        
        # Chemin vers le modèle HEF (à vérifier)
        model_path = "models/community/fluid_speech_pro/nets/front.hef"  # À adapter
        
        # Vérifier si le fichier existe
        if not os.path.exists(model_path):
            print(f"Fichier modèle non trouvé: {model_path}")
            return False
        
        stt = Speech2Text(vdevice, model_path)
        
        # Charger le fichier audio français
        audio_path = "bench/audio/fr_30s.wav"
        if not os.path.exists(audio_path):
            print(f"Fichier audio non trouvé: {audio_path}")
            return False
        
        # Lire le fichier audio
        sample_rate, audio_data = wavfile.read(audio_path)
        print(f"Fichier audio chargé: {audio_path}")
        print(f"  Fréquence d'échantillonnage: {sample_rate} Hz")
        print(f"  Durée: {len(audio_data) / sample_rate:.2f} secondes")
        
        # Convertir en format attendu (float32, normalisé)
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32768.0
        
        # Mesurer le temps de traitement
        start_time = time.time()
        
        # Transcrire l'audio
        transcription = stt.generate_all_text(audio_data=audio_data.astype('<f4'))
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        print(f"✅ Test réussi!")
        print(f"  Temps de traitement: {processing_time:.2f} secondes")
        print(f"  Facteur temps réel: {len(audio_data) / sample_rate / processing_time:.2f}x")
        print(f"  Transcription: {transcription[:200]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_french_model()
    if success:
        print("\n✅ Test du modèle français réussi!")
    else:
        print("\n❌ Test du modèle français échoué!")
