"""
Skrypt testowy: uruchamia live ReID na wybranej kamerze przez określony czas.

Użycie:
  python run_live_test.py --camera 1 --duration 20 --no-display

Skrypt tworzy obiekt PersonReIDSystem i wywołuje _process_capture na osobnym wątku,
po czym zwalnia kamerę po upłynięciu czasu testu.
"""
import argparse
import threading
import time
import cv2
from main import PersonReIDSystem


def run_test(camera_index: int, duration: int, output: str, display: bool, skip: int, device: str):
    system = PersonReIDSystem(yolo_model='yolov8n.pt', osnet_model='osnet_x1_0', device=device)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Nie można otworzyć kamery {camera_index}")
        return 1

    fps = int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) > 0 else 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap.get(cv2.CAP_PROP_FRAME_WIDTH) > 0 else 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap.get(cv2.CAP_PROP_FRAME_HEIGHT) > 0 else 480
    total_frames = -1

    out = None
    if output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output, fourcc, fps, (width, height))

    # Uruchom _process_capture w wątku
    t = threading.Thread(target=system._process_capture, args=(cap, total_frames, out, display, skip), daemon=True)
    t.start()

    print(f"Test live: kamera={camera_index}, czas={duration}s, display={display}, output={output}")
    try:
        time.sleep(duration)
    except KeyboardInterrupt:
        print("Przerwano przez użytkownika")
    finally:
        print("Zwalniam kamerę i kończę test...")
        cap.release()
        t.join(timeout=5)
        if out:
            out.release()
        if display:
            cv2.destroyAllWindows()

    print("Test zakończony.")
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=1, help='Indeks kamery')
    parser.add_argument('--duration', type=int, default=20, help='Czas testu w sekundach')
    parser.add_argument('--output', type=str, default=None, help='Opcjonalny plik wyjściowy')
    parser.add_argument('--no-display', dest='display', action='store_false', help='Wyłącz podgląd')
    parser.add_argument('--skip', type=int, default=1, help='Pomiń co n-tą klatkę')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu','cuda'], help='Urządzenie')

    args = parser.parse_args()

    run_test(args.camera, args.duration, args.output, args.display, args.skip, args.device)
