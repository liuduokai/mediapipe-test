import cv2
import mediapipe as mp
import pyautogui
from collections import deque
import time

# --- 初始化 MediaPipe Hands ---
mp_hands = mp.solutions.hands
# 这里设置最大检测一只手，灵敏度稍高一些以保证快速挥手的检测
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils  # 用于画骨骼线

# 开启摄像头
cap = cv2.VideoCapture(0)

# --- 核心算法参数与变量 ---
# 1. 历史坐标队列：保存最近 8 帧的坐标 (按 30fps 计算，约 0.26s 的动作窗)
FRAME_WINDOW_SIZE = 8
history_points = deque(maxlen=FRAME_WINDOW_SIZE)

# 2. 挥手距离阈值 (MediaPipe 坐标 0.0 - 1.0 比例值)
# 表示在时间窗内手需要横向移动 20% 的屏幕宽度才有效
MIN_SWIPE_DISTANCE_X = 0.15

# 3. 纵向偏离限制：防止上下划动误判为左右挥手
MAX_SWIPE_VARIANCE_Y = 0.10

# 4. 冷却机制：防止一次挥手触发多次按键
COOLDOWN_TIME = 0.6  # 每次挥手后冷却 0.6 秒
last_swipe_time = 0

print("控制系统已启动！")
print("请打开图片浏览器（确保焦点），大幅度左右挥手即可翻页。")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # 镜像翻转画面，操作更直观
    frame = cv2.flip(frame, 1)
    # 获取画面尺寸用于坐标转换
    h, w, c = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    current_time = time.time()

    # 初始化提示文本
    gesture_text = ""
    status_color = (255, 255, 255)  # 默认白色

    # 用于记录当前帧坐标的临时变量
    current_x = None
    current_y = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # 获取手腕（Wrist，节点 0）的归一化坐标
            wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
            current_x = wrist.x
            current_y = wrist.y

            # 可选：绘制手部骨骼以协助调试
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # 将当前坐标加入历史队列
            history_points.append((current_x, current_y, current_time))

            # --- 核心挥手检测逻辑 ---
            # 只有当冷却时间已过，且历史队列已满时才检测
            if (current_time - last_swipe_time) > COOLDOWN_TIME and len(history_points) == FRAME_WINDOW_SIZE:

                # 获取队列中最老的参考点 (时间窗起始点)
                start_x, start_y, _ = history_points[0]

                # 计算总位移
                delta_x = current_x - start_x
                delta_y = current_y - start_y

                # 查看在检测窗内手划动的直线距离（可选，用于可视化调试）
                if abs(delta_x) > 0.05:  # 只画出有明显动作的部分
                    start_point = (int(start_x * w), int(start_y * h))
                    end_point = (int(current_x * w), int(current_y * h))
                    cv2.line(frame, start_point, end_point, (255, 0, 0), 3)  # 画出挥动轨迹线（蓝色）

                # 判定条件 1：纵向偏离不能太大 (防止上下斜向挥动)
                if abs(delta_y) < MAX_SWIPE_VARIANCE_Y:

                    # 判定条件 2：横向位移必须超过设定的“一定距离”
                    if delta_x > MIN_SWIPE_DISTANCE_X:
                        # 从左向右挥 (在镜像画面中是右手向屏幕右侧挥动)
                        gesture_text = "SWIPE RIGHT -> NEXT"
                        status_color = (0, 255, 0)  # 绿色
                        pyautogui.press('down')  # 模拟按下向右箭头键
                        last_swipe_time = current_time
                        history_points.clear()  # 清空队列，强制重新收集

                    elif delta_x < -MIN_SWIPE_DISTANCE_X:
                        # 从右向左挥
                        gesture_text = "<- SWIPE LEFT -> PREV"
                        status_color = (0, 0, 255)  # 红色
                        pyautogui.press('up')  # 模拟按下向左箭头键
                        last_swipe_time = current_time
                        history_points.clear()  # 清空队列

    else:
        # 如果手消失了，清空历史队列以防画面抖动导致误判
        history_points.clear()

    # --- 界面反馈 ---
    # 显示判定阈值的范围线（可选，协助调整阈值）
    cv2.line(frame, (int(w * 0.1), 0), (int(w * 0.1), h), (100, 100, 100), 1)
    cv2.line(frame, (int(w * 0.9), 0), (int(w * 0.9), h), (100, 100, 100), 1)

    # 显示状态和检测结果
    if gesture_text:
        cv2.putText(frame, gesture_text, (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, status_color, 4)
    else:
        # 显示当前坐标位置（比例值），协助调试
        if current_x is not None:
            cv2.putText(frame, f"Wrist X: {current_x:.2f}", (int(current_x * w), int(current_y * h) - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    cv2.imshow('Complex Hand Gesture Control', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()