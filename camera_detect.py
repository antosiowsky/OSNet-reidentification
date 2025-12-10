"""
Prosty skrypt do wykrywania dostępnych kamer przez OpenCV.
Testuje indeksy od 0 do 7 i wypisuje te, które zwracają poprawną klatkę.

Użycie:
  python camera_detect.py
"""
import cv2
import time

def test_cameras(max_idx=7, wait=0.5):
    available = []
    print(f"Testuję kamery od 0 do {max_idx}...")
    for i in range(max_idx+1):
        cap = cv2.VideoCapture(i)
        # krótka pauza na inicjalizację
        time.sleep(wait)
        ret, frame = cap.read()
        if ret and frame is not None:
            print(f"Index {i}: OK (rozmiar: {frame.shape})")
            available.append(i)
        else:
            print(f"Index {i}: brak obrazu")
        cap.release()
    return available

if __name__ == '__main__':
    cams = test_cameras(7, 0.5)
    if len(cams) == 0:
        print("Nie znaleziono żadnej działającej kamery (0-7). Upewnij się, że DroidCam jest uruchomiony i widoczny jako wirtualna kamera.")
    else:
        print("Dostępne kamery:", cams)