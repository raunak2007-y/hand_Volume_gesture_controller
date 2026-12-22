from math import dist

import cv2
import mediapipe as mp
from numpy import interp
from pycaw.pycaw import AudioUtilities

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hand = mp.solutions.hands

minvalue = 30
maxvalue = 0

handmodel = mp_hand.Hands(
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)

volume = AudioUtilities.GetSpeakers().EndpointVolume


def detect_hand(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    return image, handmodel.process(rgb)


def draw_landmarks(image, results):
    global maxvalue
    if not results.multi_hand_landmarks:
        return

    for hand_landmarks in results.multi_hand_landmarks:
        lm = hand_landmarks.landmark
        h, w, _ = image.shape

        def point(i):
            return (round(lm[i].x * w), round(lm[i].y * h))

        thumb_tip = point(4)
        index_tip = point(8)
        distance = round(dist(thumb_tip, index_tip))
        distance2 = round(dist(point(2), point(5)))

        if maxvalue == 0 or abs(distance - 2 * distance2) < 5:
            maxvalue = max(distance2 * 2, minvalue + 1)

        # 0.0 to 1.0, matching the Windows volume slider
        level = float(interp(distance, [minvalue, maxvalue], [0.0, 1.0]))
        volume.SetMasterVolumeLevelScalar(level, None)

        cv2.putText(image, f"Volume: {round(level * 100)}%", (10, 40),
                    cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 2)
        cv2.line(image, index_tip, thumb_tip, (255, 0, 0), 2)
        cv2.circle(image, thumb_tip, 15, (255, 0, 0), -1)
        cv2.circle(image, index_tip, 15, (255, 0, 0), -1)

        mp_drawing.draw_landmarks(
            image,
            hand_landmarks,
            mp_hand.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style(),
        )


webcam = cv2.VideoCapture(0)
if not webcam.isOpened():
    raise SystemExit("Could not open the webcam.")

while True:
    ok, frame = webcam.read()
    if not ok:
        print("Could not read from the webcam.")
        break

    frame, results = detect_hand(frame)
    draw_landmarks(frame, results)
    cv2.imshow("output", frame)

    if cv2.waitKey(1) & 0xFF in (27, ord("q")):  # Esc or q to quit
        break

webcam.release()
cv2.destroyAllWindows()
handmodel.close()
