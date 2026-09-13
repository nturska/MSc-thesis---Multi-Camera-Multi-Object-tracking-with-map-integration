"""Prosty podgląd maski MOG2 — korzysta z MotionMaskValidator (ten sam co w main.py)."""

from __future__ import annotations

import cv2

from src.pom_fusion import MotionMaskValidator


def run_background_subtraction(video_path: str) -> None:
    print(f"Uruchamiam wyodrębnianie tła dla pliku: {video_path}")
    validator = MotionMaskValidator()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Błąd: Nie można otworzyć pliku wideo. Sprawdź ścieżkę.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Koniec nagrania wideo.")
            break
        fg = validator.update_foreground(frame)
        cv2.imshow("Oryginalne Wideo", frame)
        cv2.imshow("Maska Ruchu (MOG2) - Wyczyszczona", fg)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_background_subtraction("data/grzybowska.mp4")
