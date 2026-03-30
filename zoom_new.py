import cv2
import mediapipe as mp
import pyautogui
from collections import deque
import time
import math

# --- 初始化 MediaPipe ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# --- 参数设置 ---
# 挥手相关参数
FRAME_WINDOW_SIZE = 8
history_points = deque(maxlen=FRAME_WINDOW_SIZE)
MIN_SWIPE_DISTANCE_X = 0.20
MAX_SWIPE_VARIANCE_Y = 0.10
SWIPE_COOLDOWN = 0.6
last_swipe_time = 0

# 缩放相关参数
ZOOM_COOLDOWN = 0.15  # 缩放触发的冷却时间（越小缩放越快，0.15 比较平滑）
last_zoom_time = 0
ZOOM_SPEED = 100  # 每次模拟滚轮滚动的刻度


# 辅助函数：计算两点间的欧式距离
def calc_distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


# 辅助函数：计算伸直的手指数量 (排除大拇指，只算食指、中指、无名指、小拇指)
def count_extended_fingers(landmarks):
    count = 0
    tips = [8, 12, 16, 20]  # 指尖节点
    mcps = [5, 9, 13, 17]  # 指根节点（指关节）
    wrist = landmarks[0]  # 手腕节点

    for tip_idx, mcp_idx in zip(tips, mcps):
        dist_tip = calc_distance(landmarks[tip_idx], wrist)
        dist_mcp = calc_distance(landmarks[mcp_idx], wrist)
        # 如果指尖到手腕的距离 > 指根到手腕的距离，说明手指是伸直的
        if dist_tip > dist_mcp:
            count += 1
    return count


last_hand_state = "NEUTRAL"
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    current_time = time.time()
    gesture_text = ""
    status_color = (255, 255, 255)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            landmarks = hand_landmarks.landmark
            wrist_x = landmarks[0].x
            wrist_y = landmarks[0].y
            extended_fingers = count_extended_fingers(landmarks)
            # 1. 确定当前帧的手势分类
            if extended_fingers >= 4:
                current_state = "PALM"
            elif extended_fingers <= 1:
                current_state = "FIST"
            else:
                current_state = "NEUTRAL"

            # 2. 检测边缘触发 (状态跳变)
            if current_state != last_hand_state:
                if last_hand_state == "FIST" and current_state == "PALM":
                    print("检测到动作：握拳 -> 张开，执行放大")
                    gesture_text = "TRIGGER: ZOOM IN"
                    status_color = (0, 255, 255)
                    pyautogui.hotkey('command', '=')  # Mac 标准放大

                elif last_hand_state == "PALM" and current_state == "FIST":
                    print("检测到动作：握拳 -> 张开，执行放大")
                    gesture_text = "TRIGGER: ZOOM OUT"
                    status_color = (255, 100, 100)
                    pyautogui.hotkey('command', '-')
                    print("检测到动作：张开 -> 握拳，执行缩小")
                else:
                    gesture_text = ""
                last_hand_state = current_state

            if extended_fingers > 0 and gesture_text == "":
                history_points.append((wrist_x, wrist_y, current_time))

                if (current_time - last_swipe_time) > SWIPE_COOLDOWN and len(history_points) == FRAME_WINDOW_SIZE:
                    start_x, start_y, _ = history_points[0]
                    delta_x = wrist_x - start_x
                    delta_y = wrist_y - start_y

                    if abs(delta_y) < MAX_SWIPE_VARIANCE_Y:
                        if delta_x > MIN_SWIPE_DISTANCE_X:
                            gesture_text = "SWIPE RIGHT -> NEXT"
                            status_color = (0, 255, 0)
                            pyautogui.press('down')
                            last_swipe_time = current_time
                            history_points.clear()
                        elif delta_x < -MIN_SWIPE_DISTANCE_X:
                            gesture_text = "<- SWIPE LEFT -> PREV"
                            status_color = (0, 0, 255)
                            pyautogui.press('up')
                            last_swipe_time = current_time
                            history_points.clear()
    else:
        history_points.clear()
        last_hand_state = "NEUTRAL"

    # 界面反馈显示
    if gesture_text:
        cv2.putText(frame, gesture_text, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)

    cv2.imshow('Minority Report System', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
