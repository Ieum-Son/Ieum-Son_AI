import yt_dlp
import cv2
import mediapipe as mp
import numpy as np
import os
# 최신 MediaPipe Tasks API 임포트
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =========================
# 1. 유튜브 다운로드
# =========================
def download_youtube(url, filename):
    ydl_opts = {
        'outtmpl': filename,
        'format': 'mp4'
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])


# =========================
# 2. 프레임 추출
# =========================
def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    return frames


# =========================
# 3. MediaPipe 좌표 추출 (최신 API 반영)
# =========================
def extract_keypoints(frames):
    all_data = []

    # 1) 다운로드한 hand_landmarker.task 모델 설정 로드
    model_path = 'hand_landmarker.task'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"🚨 '{model_path}' 파일이 없습니다! 스크립트와 같은 폴더에 다운로드 받아주세요.")

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1, # max_num_hands=1 역할
        min_hand_detection_confidence=0.5
    )

    # 2) 디텍터 생성 후 프레임별 좌표 추출
    with vision.HandLandmarker.create_from_options(options) as detector:
        for frame in frames:
            # OpenCV(BGR) 이미지를 MediaPipe 전용 이미지 포맷(RGB)으로 변환
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            # 좌표 예측 수행
            result = detector.detect(mp_image)

            # 손이 감지되었다면 좌표 추출 (기존 논리와 동일)
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                landmarks = []

                for lm in hand:
                    landmarks.extend([lm.x, lm.y, lm.z])

                all_data.append(landmarks)

    return np.array(all_data)


# =========================
# 4. 정규화 (손목 기준)
# =========================
def normalize(data):
    if len(data) == 0:
        return np.array([])
        
    normalized = []
    for frame in data:
        base_x = frame[0]
        base_y = frame[1]

        new_frame = []
        for i in range(0, len(frame), 3):
            x = frame[i] - base_x
            y = frame[i+1] - base_y
            z = frame[i+2]
            new_frame.extend([x, y, z])

        normalized.append(new_frame)

    return np.array(normalized)


# =========================
# 5. 길이 맞추기
# =========================
def fix_length(data, length=30):
    if len(data) == 0:
        return None

    if len(data) > length:
        return data[:length]
    else:
        pad = np.zeros((length - len(data), data.shape[1]))
        return np.vstack([data, pad])


# =========================
# 6. 데이터 뻥튀기 (구간 나누기)
# =========================
def make_sequences(data, seq_len=30, step=10):
    sequences = []
    
    if len(data) < seq_len:
        # 데이터가 너무 짧으면 통째로 하나만 반환하도록 예외 처리
        return [data]

    for i in range(0, len(data) - seq_len, step):
        seq = data[i:i+seq_len]
        sequences.append(seq)

    return sequences


# =========================
# 7. 전체 파이프라인
# =========================
def make_dataset(url, label):
    os.makedirs("dataset", exist_ok=True)

    video_path = f"{label}.mp4"

    print(f"\n--- [{label}] 데이터셋 생성 시작 ---")
    print("📥 다운로드 중...")
    download_youtube(url, video_path)

    print("🎞 프레임 추출 중...")
    frames = extract_frames(video_path)

    print("✋ 좌표 추출 중...")
    keypoints = extract_keypoints(frames)

    # 손이 한 번도 검출되지 않았을 때를 위한 예외 처리
    if len(keypoints) == 0:
        print(f"❌ [{label}] 영상에서 손이 전혀 감지되지 않아 데이터셋을 만들지 못했습니다.")
        return

    print("📏 정규화 중...")
    keypoints = normalize(keypoints)

    print("✂️ 시퀀스 생성 중...")
    sequences = make_sequences(keypoints)

    final_data = []

    for seq in sequences:
        fixed = fix_length(seq)
        if fixed is not None:
            final_data.append(fixed)

    if len(final_data) == 0:
        print(f"❌ [{label}] 시퀀스 데이터 생성 실패.")
        return

    final_data = np.array(final_data)

    save_path = f"dataset/{label}.npy"
    np.save(save_path, final_data)

    print(f"✅ 완료! 저장 위치: {save_path}")
    print(f"📊 데이터 형태: {final_data.shape}")


# =========================
# 사용 예시
# =========================
if __name__ == "__main__":
    make_dataset(
        "https://www.youtube.com/shorts/veVuXKImiis",
        "I"
    )

    make_dataset(
        "https://www.youtube.com/shorts/-FsRzTp0Qxw",
        "You"
    )

    make_dataset(
        "https://youtu.be/4d9RSxd7Soo?si=aquDGpJ_2_0M9Kgo",
        "ThankYou"
    )