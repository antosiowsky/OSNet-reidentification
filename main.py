"""
Person Re-identification System
--------------------------------
Główny skrypt systemu ReID łączący:
- YOLOv8 do detekcji osób
- OSNet do ekstrakcji cech i identyfikacji

Autor: Senior Computer Vision Engineer
Data: 2025-12-02
"""

import cv2
import numpy as np
from ultralytics import YOLO
from reid_engine import ReIDEngine
from hungarian_matcher import hungarian_match
import argparse
import time
from pathlib import Path


class PersonReIDSystem:
    """
    Kompletny system Re-identyfikacji Osób z wideo CCTV.
    """
    
    def __init__(self, 
                 yolo_model: str = 'yolov8n.pt',
                 osnet_model: str = 'osnet_x1_0',
                 similarity_threshold: float = 0.5,
                 confidence_threshold: float = 0.5,
                 device: str = 'cuda',
                 save_crops: bool = False,
                 crops_dir: str = 'output/crops',
                 yolo_imgsz: int = 480):
        """
        Inicjalizacja systemu ReID.
        
        Args:
            yolo_model: Ścieżka do modelu YOLO (np. yolov8n.pt, yolov8s.pt)
            osnet_model: Nazwa modelu OSNet
            similarity_threshold: Próg podobieństwa dla ReID (0.0-1.0)
            confidence_threshold: Próg pewności detekcji YOLO (0.0-1.0)
            device: Urządzenie obliczeniowe ('cuda' lub 'cpu')
        """
        print("="*60)
        print("INICJALIZACJA SYSTEMU RE-IDENTIFICATION")
        print("="*60)
        
        # Inicjalizacja detektora YOLOv8
        print(f"\n[1/2] Ładowanie YOLOv8 ({yolo_model})...")
        self.yolo = YOLO(yolo_model)
        self.confidence_threshold = confidence_threshold
        self.yolo_imgsz = yolo_imgsz  # Mniejszy rozmiar = szybsze inference
        
        # Zapis cropów
        self.save_crops = save_crops
        self.crops_dir = Path(crops_dir)
        if self.save_crops:
            self.crops_dir.mkdir(parents=True, exist_ok=True)
            print(f"💾 Zapisywanie cropów do: {self.crops_dir}")
        
        # Inicjalizacja silnika ReID (OSNet)
        print(f"\n[2/2] Inicjalizacja ReID Engine (OSNet)...")
        self.reid_engine = ReIDEngine(
            model_name=osnet_model,
            device=device
        )
        self.similarity_threshold = similarity_threshold
        
        # Kolory dla rysowania bounding boxes (różne dla każdego ID)
        self.colors = self._generate_colors(50)
        
        print("\n" + "="*60)
        print("SYSTEM GOTOWY DO PRACY!")
        print("="*60 + "\n")
    
    def _generate_colors(self, n: int) -> list:
        """
        Generuje listę n różnych kolorów dla wizualizacji.
        
        Args:
            n: Liczba kolorów do wygenerowania
            
        Returns:
            Lista krotek BGR
        """
        np.random.seed(42)  # Dla powtarzalności
        colors = []
        for i in range(n):
            colors.append(tuple(map(int, np.random.randint(0, 255, 3))))
        return colors
    
    def _get_color(self, person_id: int) -> tuple:
        """Zwraca kolor dla danego ID osoby."""
        return self.colors[person_id % len(self.colors)]
    
    def detect_persons(self, frame: np.ndarray) -> list:
        """
        Wykrywanie osób na klatce wideo przy użyciu YOLOv8.
        
        Args:
            frame: Klatka wideo (BGR)
            
        Returns:
            Lista detekcji: [{'bbox': [x1, y1, x2, y2], 'confidence': float}, ...]
        """
        # Detekcja obiektów (z mniejszą rozdzielczością dla przyspieszenia)
        results = self.yolo(frame, verbose=False, imgsz=self.yolo_imgsz)[0]
        
        detections = []
        
        # Filtrowanie tylko osób (klasa 0 w COCO dataset)
        for box in results.boxes:
            # Sprawdź czy to osoba (class_id = 0)
            if int(box.cls) == 0:
                confidence = float(box.conf)
                
                # Filtruj według progu pewności
                if confidence >= self.confidence_threshold:
                    # Bounding box: [x1, y1, x2, y2]
                    bbox = box.xyxy[0].cpu().numpy().astype(int)
                    
                    detections.append({
                        'bbox': bbox,
                        'confidence': confidence
                    })
        
        return detections
    
    def crop_person(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        """
        Wycina Region of Interest (ROI) osoby z klatki.
        
        Args:
            frame: Klatka wideo (BGR)
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Wycięty obraz osoby
        """
        x1, y1, x2, y2 = bbox
        
        # Zabezpieczenie przed wyjściem poza granice obrazu
        h, w = frame.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        # Wycięcie ROI
        person_img = frame[y1:y2, x1:x2]
        
        return person_img
    
    def draw_results(self, frame: np.ndarray, detections: list, person_ids: list) -> np.ndarray:
        """
        Rysuje bounding boxy i ID na klatce wideo.
        
        Args:
            frame: Klatka wideo (BGR)
            detections: Lista detekcji z bboxami
            person_ids: Lista przypisanych ID odpowiadająca detekcjom
            
        Returns:
            Klatka z narysowanymi rezultatami
        """
        frame_copy = frame.copy()
        
        for detection, person_id in zip(detections, person_ids):
            bbox = detection['bbox']
            confidence = detection['confidence']
            x1, y1, x2, y2 = bbox
            
            # Wybierz kolor na podstawie ID
            color = self._get_color(person_id)
            
            # Rysuj bounding box
            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, 2)
            
            # Przygotuj tekst z ID i confidence
            label = f"ID: {person_id} ({confidence:.2f})"
            
            # Tło dla tekstu (lepsze czytanie)
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame_copy, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
            
            # Tekst
            cv2.putText(frame_copy, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame_copy
    
    def _save_person_crop(self, detection: dict, frame: np.ndarray, person_id: int):
        """Zapisuje crop osoby do folderu output/crops/ID_X/."""
        person_dir = self.crops_dir / f"ID_{person_id}"
        person_dir.mkdir(exist_ok=True)
        
        bbox = detection['bbox']
        crop = self.crop_person(frame, bbox)
        
        if crop.size > 0:
            timestamp = int(time.time() * 1000)
            filename = person_dir / f"{timestamp}.jpg"
            cv2.imwrite(str(filename), crop)

    def _process_capture(self, cap: cv2.VideoCapture, total_frames: int, out, display: bool, skip_frames: int):
        """
        Wspólna pętla przetwarzająca obiekt VideoCapture.
        Umożliwia wielokrotne użycie tej samej logiki dla plików i kamer.
        """
        frame_count = 0
        processed_count = 0
        start_time = time.time()

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            # Przetwarzaj co n-tą klatkę
            if frame_count % skip_frames != 0:
                continue

            processed_count += 1

            # Czyszczenie galerii co 100 klatek - usuwa nieaktywne osoby
            if processed_count % 100 == 0:
                self.reid_engine.clean_inactive_persons(time.time())

            # === GŁÓWNY PIPELINE ===
            # 1. Detekcja osób
            detections = self.detect_persons(frame)

            # 2. Re-identyfikacja z użyciem Hungarian Algorithm
            # Zbieramy embeddingi dla wszystkich detekcji
            embeddings = []
            for detection in detections:
                person_img = self.crop_person(frame, detection['bbox'])
                if person_img.size == 0:
                    embeddings.append(None)
                    continue
                emb = self.reid_engine.extract_features(person_img)
                embeddings.append(emb)

            person_ids = [-1] * len(embeddings)

            # Jeśli galeria jest pusta, każdemu embeddingowi przypisz nowy ID
            if self.reid_engine.get_gallery_size() == 0:
                for i, emb in enumerate(embeddings):
                    if emb is None:
                        person_ids[i] = -1
                    else:
                        person_ids[i] = self.reid_engine.add_new_person(emb)
            else:
                # Buduj macierz podobieństw (detekcje x galeria)
                valid_embeddings = [(i, emb) for i, emb in enumerate(embeddings) if emb is not None]
                
                if len(valid_embeddings) > 0:
                    gallery_ids = [p['id'] for p in self.reid_engine.gallery]
                    
                    # Macierz podobieństw
                    similarity_matrix = np.zeros((len(valid_embeddings), len(gallery_ids)))
                    for i, (det_idx, emb) in enumerate(valid_embeddings):
                        for j, gallery_id in enumerate(gallery_ids):
                            gallery_emb = self.reid_engine.gallery[j]['embedding']
                            similarity_matrix[i, j] = self.reid_engine.compute_similarity(emb, gallery_emb)
                    
                    # Hungarian matching - optymalne przypisanie
                    matched, unmatched_dets, unmatched_gal = hungarian_match(
                        similarity_matrix, 
                        self.similarity_threshold
                    )
                    
                    # Przypisz dopasowane pary
                    for det_matrix_idx, gal_matrix_idx in matched:
                        det_idx = valid_embeddings[det_matrix_idx][0]
                        gallery_id = gallery_ids[gal_matrix_idx]
                        person_ids[det_idx] = gallery_id
                        # Aktualizuj embedding w galerii
                        self.reid_engine.update_person(gallery_id, embeddings[det_idx])
                    
                    # Dodaj nowe osoby dla niedopasowanych detekcji
                    for det_matrix_idx in unmatched_dets:
                        det_idx = valid_embeddings[det_matrix_idx][0]
                        new_id = self.reid_engine.add_new_person(embeddings[det_idx])
                        person_ids[det_idx] = new_id
                        if self.save_crops:
                            self._save_person_crop(detections[det_idx], frame, new_id)

            # 3. Wizualizacja
            result_frame = self.draw_results(frame, detections, person_ids)

            # Dodaj informacje na ekranie
            info_text = f"Klatka: {frame_count}/{total_frames if total_frames>0 else '?'} | Wykryto: {len(detections)} | Galeria: {self.reid_engine.get_gallery_size()}"
            cv2.putText(result_frame, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 4. Zapis/wyświetlanie
            if out:
                out.write(result_frame)

            if display:
                cv2.imshow('Person Re-Identification System', result_frame)

                # ESC aby zakończyć
                if cv2.waitKey(1) & 0xFF == 27:
                    print("\n⚠️ Przerwano przez użytkownika")
                    break

            # Progress
            if processed_count % 30 == 0:
                elapsed = time.time() - start_time
                fps_processing = processed_count / elapsed if elapsed > 0 else 0
                print(f"⏳ Przetworzono: {processed_count} klatek | "
                      f"FPS: {fps_processing:.1f} | "
                      f"Galeria: {self.reid_engine.get_gallery_size()} osób")

        # Podsumowanie
        elapsed = time.time() - start_time
        print("\n" + "="*60)
        print("PRZETWARZANIE ZAKOŃCZONE")
        print("="*60)
        print(f"✅ Przetworzono: {processed_count} klatek")
        print(f"⏱️  Czas: {elapsed:.2f}s")
        print(f"🎯 Średni FPS: {processed_count/elapsed:.2f}" if elapsed>0 else "🎯 Średni FPS: 0")
        print(f"👥 Unikalnych osób: {self.reid_engine.get_gallery_size()}")
        print("="*60 + "\n")

    def process_camera(self, camera_index: int = 0, output_path: str = None, display: bool = True, skip_frames: int = 1) -> None:
        """
        Uruchamia przetwarzanie na żywo z podłączonej kamery.
        Args:
            camera_index: Indeks kamery (np. 0)
            output_path: Opcjonalna ścieżka do zapisu
            display: Czy wyświetlać okno
            skip_frames: Przetwarzaj co n-tą klatkę
        """
        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            raise ValueError(f"Nie można otworzyć kamery: {camera_index}")

        # Parametry kamery (dla zapisu potrzebujemy rozdzielczości)
        fps = int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) > 0 else 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap.get(cv2.CAP_PROP_FRAME_WIDTH) > 0 else 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap.get(cv2.CAP_PROP_FRAME_HEIGHT) > 0 else 480
        total_frames = -1  # Nieznana liczba klatek dla strumienia na żywo

        print(f"\n📹 Live Camera: index={camera_index}")
        print(f"   Rozdzielczość: {width}x{height}")
        print(f"   FPS (zadeklarowane): {fps}")

        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"💾 Zapisywanie do: {output_path}\n")

        try:
            self._process_capture(cap, total_frames, out, display, skip_frames)
        finally:
            cap.release()
            if out:
                out.release()
            if display:
                cv2.destroyAllWindows()
    
    def process_video(self, 
                     video_path: str, 
                     output_path: str = None,
                     display: bool = True,
                     skip_frames: int = 1) -> None:
        """
        Główna funkcja przetwarzania wideo.
        
        Pipeline:
        1. Odczytaj klatkę z wideo
        2. Wykryj osoby (YOLOv8)
        3. Dla każdej osoby:
           a. Wytnij ROI
           b. Ekstrakcja cech (OSNet)
           c. Identyfikacja (porównanie z galerią)
        4. Narysuj rezultaty
        5. Zapisz/wyświetl
        
        Args:
            video_path: Ścieżka do pliku wideo wejściowego
            output_path: Ścieżka do pliku wideo wyjściowego (opcjonalne)
            display: Czy wyświetlać wideo w czasie rzeczywistym
            skip_frames: Przetwarzaj co n-tą klatkę (dla przyspieszenia)
        """
        # Otwórz wideo
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Nie można otworzyć pliku wideo: {video_path}")
        
        # Parametry wideo
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\n📹 Wideo: {Path(video_path).name}")
        print(f"   Rozdzielczość: {width}x{height}")
        print(f"   FPS: {fps}")
        print(f"   Klatki: {total_frames}")
        print(f"   Przetwarzanie: co {skip_frames} klatka\n")
        
        # Przygotuj VideoWriter jeśli zapisujemy wynik
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"💾 Zapisywanie do: {output_path}\n")

        # Użyj wspólnej funkcji przetwarzającej obiekt VideoCapture
        try:
            self._process_capture(cap, total_frames, out, display, skip_frames)
        finally:
            cap.release()
            if out:
                out.release()
            if display:
                cv2.destroyAllWindows()


def main():
    """Punkt wejścia programu."""
    
    parser = argparse.ArgumentParser(
        description='System Re-identyfikacji Osób (YOLOv8 + OSNet)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Przykłady użycia:

  # Podstawowe przetwarzanie (wyświetlanie)
  python main.py --input video.mp4

  # Przetwarzanie i zapis wyniku
  python main.py --input video.mp4 --output output.mp4

  # Dostosowane parametry
  python main.py --input video.mp4 --threshold 0.7 --confidence 0.6 --skip 2

  # Użycie CPU zamiast GPU
  python main.py --input video.mp4 --device cpu
        """
    )
    
    parser.add_argument('--input', '-i', type=str, required=False, default=None,
                       help='Ścieżka do pliku wideo wejściowego (wymagane jeśli nie używasz --live)')
    
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Ścieżka do pliku wideo wyjściowego (opcjonalnie)')
    
    parser.add_argument('--yolo-model', type=str, default='yolov8n.pt',
                       help='Model YOLO (yolov8n.pt, yolov8s.pt, yolov8m.pt)')
    
    parser.add_argument('--osnet-model', type=str, default='osnet_x1_0',
                       help='Model OSNet (osnet_x1_0, osnet_x0_75, osnet_x0_5)')
    
    parser.add_argument('--threshold', '-t', type=float, default=0.5,
                       help='Próg podobieństwa ReID (0.0-1.0, domyślnie: 0.5, niższy = łatwiejsza reidentyfikacja)')
    
    parser.add_argument('--confidence', '-c', type=float, default=0.5,
                       help='Próg pewności YOLO (0.0-1.0, domyślnie: 0.5)')
    
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Urządzenie obliczeniowe (domyślnie: cuda)')
    
    parser.add_argument('--skip', type=int, default=2,
                       help='Przetwarzaj co n-tą klatkę (domyślnie: 2 dla lepszego FPS)')
    
    parser.add_argument('--no-display', action='store_true',
                       help='Wyłącz wyświetlanie wideo (tylko zapis)')

    parser.add_argument('--live', action='store_true',
                       help='Włącz tryb przetwarzania na żywo z kamery')

    parser.add_argument('--camera', type=int, default=0,
                       help='Indeks kamery do użycia w trybie live (domyślnie: 0)')
    
    parser.add_argument('--save-crops', action='store_true',
                       help='Zapisuj cropy wykrytych osób do folderu output/crops')
    
    parser.add_argument('--crops-dir', type=str, default='output/crops',
                       help='Folder do zapisywania cropów (domyślnie: output/crops)')
    
    parser.add_argument('--yolo-imgsz', type=int, default=480,
                       help='Rozmiar obrazu dla YOLO (mniejszy=szybszy, domyślnie: 480)')
    
    args = parser.parse_args()
    
    # Wybierz tryb: live z kamery albo plik wideo
    if args.live:
        # live mode, input not required
        input_exists = True
    else:
        # Sprawdź czy plik wejściowy istnieje
        if not Path(args.input).exists():
            print(f"❌ BŁĄD: Plik wideo nie istnieje: {args.input}")
            return
    
    # Inicjalizuj system
    try:
        system = PersonReIDSystem(
            yolo_model=args.yolo_model,
            osnet_model=args.osnet_model,
            similarity_threshold=args.threshold,
            confidence_threshold=args.confidence,
            device=args.device,
            save_crops=args.save_crops,
            crops_dir=args.crops_dir,
            yolo_imgsz=args.yolo_imgsz
        )
        
        # Przetwarzanie: live lub plik
        if args.live:
            system.process_camera(
                camera_index=args.camera,
                output_path=args.output,
                display=not args.no_display,
                skip_frames=args.skip
            )
        else:
            system.process_video(
                video_path=args.input,
                output_path=args.output,
                display=not args.no_display,
                skip_frames=args.skip
            )
        
    except Exception as e:
        print(f"\n❌ BŁĄD: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
