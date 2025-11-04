import cv2
import numpy as np
import random

def draw_weather_effect(frame, emotion):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    
    if emotion == 'happy':
        # SOLEIL avec rayons
        center = (w - 100, 100)
        cv2.circle(overlay, center, 40, (0, 215, 255), -1)
        for angle in range(0, 360, 30):
            end_x = int(center[0] + 70 * np.cos(np.radians(angle)))
            end_y = int(center[1] + 70 * np.sin(np.radians(angle)))
            cv2.line(overlay, center, (end_x, end_y), (0, 215, 255), 3)
    
    elif emotion == 'sad':
        # gouttes qui tombent
        for _ in range(30):
            x = random.randint(0, w)
            y = random.randint(0, h)
            cv2.line(overlay, (x, y), (x+2, y+20), (200, 150, 100), 2)
    
    elif emotion == 'angry':
        # éclairs rouges
        for _ in range(3):
            x1 = random.randint(0, w)
            points = [(x1, 0), 
                     (x1 + random.randint(-50, 50), h//3),
                     (x1 + random.randint(-50, 50), 2*h//3),
                     (x1 + random.randint(-50, 50), h)]
            cv2.polylines(overlay, [np.array(points)], False, (0, 100, 255), 4)
        # Fond rougeâtre
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 100), -1)
        frame = cv2.addWeighted(frame, 0.9, overlay, 0.1, 0)
        return frame
    
    elif emotion == 'fear':
        # BROUILLARD gris
        cv2.rectangle(overlay, (0, 0), (w, h), (100, 100, 100), -1)
        frame = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
        return frame
    
    elif emotion == 'surprise':
        # ÉTOILES scintillantes
        for _ in range(25):
            x = random.randint(0, w)
            y = random.randint(0, h)
            size = random.randint(2, 5)
            cv2.circle(overlay, (x, y), size, (0, 255, 255), -1)
            # Croix pour effet étoile
            cv2.line(overlay, (x-size*2, y), (x+size*2, y), (255, 255, 255), 1)
            cv2.line(overlay, (x, y-size*2), (x, y+size*2), (255, 255, 255), 1)
    
    elif emotion == 'disgust':
        # TOXIQUE - bulles vertes
        for _ in range(15):
            x = random.randint(0, w)
            y = random.randint(h//2, h)
            radius = random.randint(5, 15)
            cv2.circle(overlay, (x, y), radius, (0, 200, 0), 2)
        # Teinte verte
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 50, 0), -1)
        frame = cv2.addWeighted(frame, 0.85, overlay, 0.15, 0)
        return frame
    
    elif emotion == 'neutral':
        # NUAGES blancs
        cloud_positions = [(100, 80), (250, 60), (400, 90)]
        for cx, cy in cloud_positions:
            cv2.circle(overlay, (cx, cy), 30, (220, 220, 220), -1)
            cv2.circle(overlay, (cx+25, cy), 25, (220, 220, 220), -1)
            cv2.circle(overlay, (cx-25, cy), 25, (220, 220, 220), -1)
    
    
    frame = cv2.addWeighted(frame, 0.85, overlay, 0.15, 0)
    return frame


stream = cv2.VideoCapture(0) # stream is video capture object, 0 is system default camera
emotions = ['happy', 'sad', 'angry', 'fear', 'surprise', 'disgust', 'neutral']
currentIndex = 0

if not stream.isOpened(): # if no webcam output
    print("No stream!")
    exit()

# ret: boolean true if frame is displayed successfully
# frame : current frame (30 fps)
while True: # main loop
    ret, frame = stream.read() 
    if not ret:
        print("No stream (ret)")
        break

    frame = cv2.flip(frame, 1)
    emotion = emotions[currentIndex]
    frame = draw_weather_effect(frame, emotion)

    cv2.putText(frame, f"TEST: {emotion.upper()}", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    
    cv2.putText(frame, "ESPACE pour changer", (20, frame.shape[0] - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # imshow is a window, titled Webcam and contains the current frame
    key = cv2.waitKey(1) & 0xFF
    cv2.imshow("Webcam!", frame)
    if key == ord('q'): # exits if Q is pressed
        break
    elif key == ord(' '):
        currentIndex = (currentIndex + 1) % len(emotions)

print("Press Q to exit")

stream.release() # stops the webcame usage by the program
cv2.destroyAllWindows() # closes all opencv windows

