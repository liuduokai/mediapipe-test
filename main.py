import cv2
import mediapipe as mp
import pyautogui

# 初始化 MediaPipe 姿态检测
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)

# --- 新增：用于追踪位移的变量 ---
prev_wrist_y = None
threshold = 0.03  # 灵敏度阈值（0.01-0.05之间调节），越大越不灵敏但越稳
scroll_speed = 40  # 每次滚动的行数

print("控制系统已启动！快速上下挥动手臂即可滚动页面。")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # 镜像翻转画面，让操作更符合直觉（左手动，画面左边动）
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)

    if results.pose_landmarks:
        # 获取右手手腕当前 Y 坐标
        current_wrist_y = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST].y

        # 如果不是第一帧，就开始计算位移
        if prev_wrist_y is not None:
            delta_y = current_wrist_y - prev_wrist_y

            # MediaPipe Y轴：向上移动 delta 为负，向下移动 delta 为正
            if delta_y < -threshold:  # 向上快速移动
                pyautogui.scroll(scroll_speed)
                cv2.putText(frame, "SWIPE UP", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            elif delta_y > threshold:  # 向下快速移动
                pyautogui.scroll(-scroll_speed)
                cv2.putText(frame, "SWIPE DOWN", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # 更新上一帧坐标
        prev_wrist_y = current_wrist_y

    cv2.imshow('Motion Control (Movement Based)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()