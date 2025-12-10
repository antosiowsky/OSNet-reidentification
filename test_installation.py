"""
Test Script - Sprawdzenie instalacji i podstawowej funkcjonalności
"""

import sys

def test_imports():
    """Test importów bibliotek."""
    print("=" * 60)
    print("TEST 1: Sprawdzanie importów...")
    print("=" * 60)
    
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
        print(f"   CUDA dostępne: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   CUDA wersja: {torch.version.cuda}")
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"❌ PyTorch: {e}")
        return False
    
    try:
        import torchvision
        print(f"✅ TorchVision {torchvision.__version__}")
    except ImportError as e:
        print(f"❌ TorchVision: {e}")
        return False
    
    try:
        import torchreid
        print(f"✅ Torchreid zainstalowany")
    except ImportError as e:
        print(f"❌ Torchreid: {e}")
        return False
    
    try:
        from ultralytics import YOLO
        print(f"✅ Ultralytics (YOLOv8) zainstalowany")
    except ImportError as e:
        print(f"❌ Ultralytics: {e}")
        return False
    
    try:
        import cv2
        print(f"✅ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"❌ OpenCV: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✅ NumPy {np.__version__}")
    except ImportError as e:
        print(f"❌ NumPy: {e}")
        return False
    
    print("\n✅ Wszystkie biblioteki zainstalowane poprawnie!\n")
    return True


def test_reid_engine():
    """Test ReID Engine."""
    print("=" * 60)
    print("TEST 2: Sprawdzanie ReID Engine...")
    print("=" * 60)
    
    try:
        from reid_engine import ReIDEngine
        import numpy as np
        
        # Inicjalizacja (może potrwać - pobieranie modelu)
        print("Inicjalizacja OSNet (może potrwać przy pierwszym uruchomieniu)...")
        engine = ReIDEngine(device='cuda' if __import__('torch').cuda.is_available() else 'cpu')
        
        # Test z pustym obrazem
        dummy_image = np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
        
        print("Test ekstrakcji cech...")
        embedding = engine.extract_features(dummy_image)
        print(f"✅ Embedding shape: {embedding.shape}")
        print(f"✅ Embedding znormalizowany: {np.linalg.norm(embedding):.4f} (powinno być ~1.0)")
        
        print("Test identyfikacji...")
        person_id = engine.identify_person(embedding)
        print(f"✅ Przypisano ID: {person_id}")
        print(f"✅ Rozmiar galerii: {engine.get_gallery_size()}")
        
        print("\n✅ ReID Engine działa poprawnie!\n")
        return True
        
    except Exception as e:
        print(f"❌ Błąd ReID Engine: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_yolo():
    """Test YOLOv8."""
    print("=" * 60)
    print("TEST 3: Sprawdzanie YOLOv8...")
    print("=" * 60)
    
    try:
        from ultralytics import YOLO
        import numpy as np
        
        print("Ładowanie YOLOv8n (może potrwać przy pierwszym uruchomieniu)...")
        model = YOLO('yolov8n.pt')
        
        # Test z pustym obrazem
        dummy_frame = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        print("Test detekcji...")
        results = model(dummy_frame, verbose=False)
        print(f"✅ Detekcja zakończona")
        print(f"✅ Wykryte obiekty: {len(results[0].boxes)}")
        
        print("\n✅ YOLOv8 działa poprawnie!\n")
        return True
        
    except Exception as e:
        print(f"❌ Błąd YOLOv8: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Główna funkcja testowa."""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 10 + "TEST INSTALACJI SYSTEMU REID" + " " * 20 + "║")
    print("╚" + "═" * 58 + "╝")
    print("\n")
    
    results = []
    
    # Test 1: Importy
    results.append(("Importy bibliotek", test_imports()))
    
    # Test 2: ReID Engine
    if results[0][1]:
        results.append(("ReID Engine", test_reid_engine()))
    else:
        print("⚠️ Pomijam test ReID Engine (brak wymaganych bibliotek)\n")
        results.append(("ReID Engine", False))
    
    # Test 3: YOLO
    if results[0][1]:
        results.append(("YOLOv8", test_yolo()))
    else:
        print("⚠️ Pomijam test YOLOv8 (brak wymaganych bibliotek)\n")
        results.append(("YOLOv8", False))
    
    # Podsumowanie
    print("\n")
    print("=" * 60)
    print("PODSUMOWANIE TESTÓW")
    print("=" * 60)
    
    for test_name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    all_passed = all(result[1] for result in results)
    
    print("=" * 60)
    if all_passed:
        print("🎉 WSZYSTKIE TESTY PRZESZŁY POMYŚLNIE!")
        print("System jest gotowy do użycia. Uruchom:")
        print("  python main.py --input twoje_video.mp4")
    else:
        print("⚠️ NIEKTÓRE TESTY NIE POWIODŁY SIĘ")
        print("Sprawdź komunikaty błędów powyżej.")
        print("Upewnij się, że zainstalowałeś wszystkie zależności:")
        print("  pip install -r requirements.txt")
    print("=" * 60)
    print("\n")
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
