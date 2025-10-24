import cv2
import mediapipe as mp
import numpy as np
import time

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(False, max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Canvas dan variabel
canvas = None
prev_x, prev_y = 0, 0
drawing = False
pTime = 0

# Fungsi untuk mengecek apakah 5 jari terbuka
def all_fingers_open(hand_landmarks):
    tips = [4, 8, 12, 16, 20]  # ibu jari - kelingking
    finger_status = []

    # ambil tinggi (y) setiap ujung jari dan sendi bawahnya
    for tip_id in tips[1:]:  # skip ibu jari (beda logika)
        if hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[tip_id - 2].y:
            finger_status.append(1)
        else:
            finger_status.append(0)

    # logika untuk ibu jari (horizontal, bukan vertikal)
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        finger_status.append(1)
    else:
        finger_status.append(0)

    return sum(finger_status) == 5


while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)

    if canvas is None:
        canvas = np.zeros_like(img)

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            h, w, c = img.shape
            index_finger = handLms.landmark[8]
            middle_finger = handLms.landmark[12]
            cx, cy = int(index_finger.x * w), int(index_finger.y * h)
            mx, my = int(middle_finger.x * w), int(middle_finger.y * h)

            # cek apakah semua jari terbuka
            if all_fingers_open(handLms):
                canvas = np.zeros_like(img)  # clear canvas
                cv2.putText(img, "CLEAR!", (200, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
                prev_x, prev_y = 0, 0
            else:
                # hitung jarak antara telunjuk dan jari tengah
                distance = ((cx - mx) ** 2 + (cy - my) ** 2) ** 0.5

                if distance > 50:
                    drawing = True
                else:
                    drawing = False
                    prev_x, prev_y = 0, 0

                # gambar garis smooth
                if drawing:
                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = cx, cy
                    cv2.line(canvas, (prev_x, prev_y), (cx, cy), (255, 0, 255), 8)
                    prev_x, prev_y = cx, cy

                cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    # gabungkan gambar dengan canvas
    img = cv2.addWeighted(img, 0.7, canvas, 0.3, 0)

    # FPS counter
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) != 0 else 0
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (10, 70),
                cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)

    cv2.imshow("Hand Drawing (5-Finger Clear)", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
