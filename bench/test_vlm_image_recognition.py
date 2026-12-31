
import numpy as np
from PIL import Image
import time
from hailo_platform.genai import LLM
import bench_common as bc

def test_vlm_image_recognition(model_path, image_path=None):
    """Tester la reconnaissance d'image avec un modèle VLM"""
    
    print(f"Test VLM: {model_path}")
    
    try:
        # Charger le modèle
        vdevice = bc.get_vdevice()
        vlm = LLM(vdevice, model_path)
        
        # Créer une image de test si aucune n'est fournie
        if image_path is None:
            # Créer une image simple (carré rouge)
            img = Image.new('RGB', (224, 224), color='red')
        else:
            img = Image.open(image_path).convert('RGB')
            img = img.resize((224, 224))
        
        # Convertir en numpy array
        img_array = np.array(img, dtype=np.uint8)
        
        # Prompt pour la reconnaissance d'image
        prompt = "Décris cette image en détail."
        
        # Mesurer le temps de traitement
        start_time = time.time()
        
        # Générer la réponse avec l'image
        response = vlm.generate(
            prompt=prompt,
            frames=[img_array],
            max_generated_tokens=100
        )
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        print(f"✅ Test réussi!")
        print(f"  Temps de traitement: {processing_time:.2f} secondes")
        print(f"  Réponse: {response[:200]}...")
        
        return {
            'model': model_path,
            'processing_time': processing_time,
            'response_length': len(response),
            'success': True
        }
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return {
            'model': model_path,
            'error': str(e),
            'success': False
        }

if __name__ == "__main__":
    # Tester les modèles VLM disponibles
    vlm_models = [
        "models/genai/Qwen2-VL-2B-Instruct.hef",
        "models/genai/Qwen3-VL-2B-Instruct.hef", 
        "models/genai/Qwen3-VL-4B-Instruct.hef"
    ]
    
    results = []
    for model in vlm_models:
        result = test_vlm_image_recognition(model)
        results.append(result)
    
    # Analyser les résultats
    print("\n=== RÉSULTATS DES TESTS VLM ===")
    successful_results = [r for r in results if r['success']]
    
    if successful_results:
        # Trier par temps de traitement
        successful_results.sort(key=lambda x: x['processing_time'])
        
        print("Classement par temps de traitement:")
        for i, result in enumerate(successful_results, 1):
            print(f"{i}. {result['model']}: {result['processing_time']:.2f}s")
        
        best_model = successful_results[0]
        print(f"\nMeilleur modèle: {best_model['model']} ({best_model['processing_time']:.2f}s)")
    else:
        print("Aucun test VLM n'a réussi")
