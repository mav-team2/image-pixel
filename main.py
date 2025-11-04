import cv2
import numpy as np
import argparse
import os
import json


def extract_colormap(frame: np.ndarray, num_colors: int = 16) -> np.ndarray:
    """프레임에서 컬러맵 추출 (KMeans 클러스터링)"""
    data = frame.reshape((-1, 3)).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centers = cv2.kmeans(data, num_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    return np.uint8(centers)


def apply_colormap(frame: np.ndarray, colormap: np.ndarray) -> np.ndarray:
    """미리 계산된 컬러맵을 프레임에 적용 (최적화 버전)"""
    height, width = frame.shape[:2]
    data = frame.reshape((-1, 3))

    # 방법 1: scipy.spatial.cKDTree 사용 (가장 빠름, scipy 필요)
    # 픽셀 수가 많을 때 유리
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(colormap)
        _, labels = tree.query(data, k=1)
        quantized = colormap[labels].reshape(height, width, 3)
        return quantized
    except ImportError:
        pass

    # 방법 2: Broadcasting 최적화 (scipy 없을 때)
    # 메모리 효율적인 배치 처리
    batch_size = 10000  # 메모리 사용량 조절
    num_pixels = data.shape[0]
    labels = np.zeros(num_pixels, dtype=np.int32)

    for i in range(0, num_pixels, batch_size):
        end = min(i + batch_size, num_pixels)
        batch = data[i:end].astype(np.float32)

        # 유클리드 거리 계산 (제곱 거리로 충분)
        distances = np.sum((batch[:, np.newaxis, :] - colormap[np.newaxis, :, :]) ** 2, axis=2)
        labels[i:end] = np.argmin(distances, axis=1)

    quantized = colormap[labels].reshape(height, width, 3)
    return quantized


def apply_colormap_fast(frame: np.ndarray, colormap: np.ndarray) -> np.ndarray:
    """컬러맵 적용 - 룩업 테이블 방식 (가장 빠름, 메모리 많이 사용)"""
    # 8비트 RGB 색공간 전체에 대한 룩업 테이블 생성
    # 주의: 256x256x256 = 16MB 메모리 사용

    # 룩업 테이블 초기화
    lut = np.zeros((256, 256, 256), dtype=np.uint8)

    # 모든 가능한 RGB 값에 대해 가장 가까운 컬러맵 인덱스 계산
    # 실제로는 사용된 색상만 계산하는 것이 효율적
    unique_colors = np.unique(frame.reshape(-1, 3), axis=0)

    for color in unique_colors:
        r, g, b = color
        distances = np.sum((colormap - color) ** 2, axis=1)
        lut[b, g, r] = np.argmin(distances)

    # 룩업 테이블을 사용하여 픽셀 매핑
    result = colormap[lut[frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]]]
    return result


def apply_colormap_vectorized(frame: np.ndarray, colormap: np.ndarray) -> np.ndarray:
    """컬러맵 적용 - 완전 벡터화 (중간 속도, 메모리 많이 사용)"""
    height, width = frame.shape[:2]
    data = frame.reshape((-1, 3)).astype(np.float32)
    colormap_float = colormap.astype(np.float32)

    # 전체 픽셀에 대해 한번에 거리 계산 (메모리 집약적)
    # 큰 이미지의 경우 메모리 부족 가능
    distances = np.sum((data[:, np.newaxis, :] - colormap_float[np.newaxis, :, :]) ** 2, axis=2)
    labels = np.argmin(distances, axis=1)

    quantized = colormap[labels].reshape(height, width, 3)
    return quantized


def pixelate_frame(frame: np.ndarray, pixel_size: int = 10, num_colors: int = 16, colormap: np.ndarray = None) -> np.ndarray:
    """단일 프레임에 픽셀화 효과 적용"""
    height, width = frame.shape[:2]

    # 1️⃣ 픽셀화 (크기 줄였다 다시 확대)
    temp = cv2.resize(frame, (width // pixel_size, height // pixel_size), interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(temp, (width, height), interpolation=cv2.INTER_NEAREST)

    # 2️⃣ 색상 수 줄이기
    if colormap is not None:
        # 미리 계산된 컬러맵 사용
        quantized = apply_colormap(pixelated, colormap)
    else:
        # 새로 컬러맵 계산
        colormap = extract_colormap(pixelated, num_colors)
        quantized = apply_colormap(pixelated, colormap)

    return quantized


def save_colormap(input_path: str, colormap_path: str, num_colors: int = 16, sample_frames: int = 10):
    """입력 이미지/비디오에서 컬러맵을 추출하여 저장"""
    # 입력이 이미지인지 비디오인지 확인
    ext = os.path.splitext(input_path)[1].lower()

    if ext in ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'):
        # 이미지에서 컬러맵 추출
        image = cv2.imread(input_path)
        if image is None:
            print(f"❌ Error: Cannot read image from {input_path}")
            return

        colormap = extract_colormap(image, num_colors)
        print(f"🎨 Extracted colormap from image with {num_colors} colors")

    elif ext in ('.mp4', '.avi', '.mov', '.mkv'):
        # 비디오에서 여러 프레임 샘플링하여 컬러맵 추출
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"❌ Error: Cannot open video file {input_path}")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = np.linspace(0, total_frames - 1, sample_frames, dtype=int)

        all_pixels = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                all_pixels.append(frame.reshape((-1, 3)))

        cap.release()

        if not all_pixels:
            print(f"❌ Error: Cannot extract frames from video")
            return

        # 모든 샘플 프레임의 픽셀을 합쳐서 컬러맵 추출
        combined_pixels = np.vstack(all_pixels).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, _, centers = cv2.kmeans(combined_pixels, num_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        colormap = np.uint8(centers)

        print(f"🎨 Extracted colormap from {sample_frames} video frames with {num_colors} colors")
    else:
        print(f"❌ Error: Unsupported file format {ext}")
        return

    # 컬러맵 저장
    colormap_data = {
        'num_colors': num_colors,
        'colormap': colormap.tolist(),
        'source': input_path
    }

    try:
        # 출력 디렉토리 생성
        colormap_dir = os.path.dirname(colormap_path)
        if colormap_dir and not os.path.exists(colormap_dir):
            os.makedirs(colormap_dir, exist_ok=True)

        with open(colormap_path, 'w') as f:
            json.dump(colormap_data, f, indent=2)
        print(f"✅ Colormap saved to {colormap_path}")

        # 컬러맵 미리보기 이미지 생성
        base_path = os.path.splitext(colormap_path)[0]
        preview_path = f"{base_path}_preview.png"
        preview = create_colormap_preview(colormap)

        success = cv2.imwrite(preview_path, preview)
        if success:
            print(f"🖼️  Colormap preview saved to {preview_path}")
        else:
            print(f"⚠️  Warning: Failed to save colormap preview to {preview_path}")

    except Exception as e:
        print(f"❌ Error: Failed to save colormap: {e}")


def load_colormap(colormap_path: str) -> np.ndarray:
    """저장된 컬러맵 로드"""
    try:
        with open(colormap_path, 'r') as f:
            colormap_data = json.load(f)

        colormap = np.array(colormap_data['colormap'], dtype=np.uint8)
        print(f"✅ Loaded colormap with {colormap_data['num_colors']} colors from {colormap_path}")
        return colormap

    except Exception as e:
        print(f"❌ Error: Failed to load colormap: {e}")
        return None


def create_colormap_preview(colormap: np.ndarray, tile_size: int = 50) -> np.ndarray:
    """컬러맵 미리보기 이미지 생성"""
    num_colors = len(colormap)
    cols = int(np.ceil(np.sqrt(num_colors)))
    rows = int(np.ceil(num_colors / cols))

    preview = np.zeros((rows * tile_size, cols * tile_size, 3), dtype=np.uint8)

    for i, color in enumerate(colormap):
        row = i // cols
        col = i % cols
        preview[row*tile_size:(row+1)*tile_size, col*tile_size:(col+1)*tile_size] = color

    return preview


def validate_output_path(output_path: str, supported_extensions: tuple) -> bool:
    """출력 경로 유효성 검사 및 디렉토리 생성"""
    # 파일 확장자 확인
    _, ext = os.path.splitext(output_path)
    if ext.lower() not in supported_extensions:
        print(f"❌ Error: Unsupported file extension '{ext}'")
        print(f"   Supported formats: {', '.join(supported_extensions)}")
        return False

    # 출력 디렉토리 생성
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir, exist_ok=True)
            print(f"📁 Created output directory: {output_dir}")
        except Exception as e:
            print(f"❌ Error: Cannot create directory {output_dir}: {e}")
            return False

    return True


def pixelate_2d_style(input_path: str, output_path: str, pixel_size: int = 10, num_colors: int = 16, colormap_path: str = None):
    """정적 이미지 파일 픽셀화"""
    # 지원되는 이미지 형식
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')

    if not validate_output_path(output_path, supported_formats):
        return

    # 컬러맵 로드 (선택적)
    colormap = None
    if colormap_path:
        colormap = load_colormap(colormap_path)
        if colormap is None:
            return

    image = cv2.imread(input_path)
    if image is None:
        print(f"❌ Error: Cannot read image from {input_path}")
        return

    result = pixelate_frame(image, pixel_size, num_colors, colormap)

    try:
        success = cv2.imwrite(output_path, result)
        if success:
            print(f"✅ 2D Pixel Art Style image saved to {output_path}")
        else:
            print(f"❌ Error: Failed to write image to {output_path}")
    except Exception as e:
        print(f"❌ Error: {e}")


def pixelate_video(input_path: str, output_path: str, pixel_size: int = 10, num_colors: int = 16, colormap_path: str = None):
    """동영상 파일 픽셀화"""
    # 지원되는 동영상 형식
    supported_formats = ('.mp4', '.avi', '.mov', '.mkv')

    if not validate_output_path(output_path, supported_formats):
        return

    # 컬러맵 로드 (선택적)
    colormap = None
    if colormap_path:
        colormap = load_colormap(colormap_path)
        if colormap is None:
            return

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        print(f"❌ Error: Cannot open video file {input_path}")
        return

    # 동영상 속성 가져오기
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 출력 동영상 설정
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not out.isOpened():
        print(f"❌ Error: Cannot create output video file {output_path}")
        cap.release()
        return

    frame_count = 0
    print(f"🎬 Processing video: {total_frames} frames at {fps} FPS")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 픽셀화 적용
        pixelated_frame = pixelate_frame(frame, pixel_size, num_colors, colormap)
        out.write(pixelated_frame)

        frame_count += 1
        if frame_count % 30 == 0:
            print(f"⏳ Progress: {frame_count}/{total_frames} frames ({frame_count*100//total_frames}%)")

    cap.release()
    out.release()
    print(f"✅ Pixelated video saved to {output_path}")


def pixelate_webcam(pixel_size: int = 10, num_colors: int = 16):
    """웹캠 실시간 픽셀화"""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Error: Cannot open webcam")
        return

    print("📹 Webcam started. Press 'q' to quit, 's' to save screenshot")
    screenshot_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Error: Cannot read frame from webcam")
            break

        # 픽셀화 적용
        pixelated_frame = pixelate_frame(frame, pixel_size, num_colors)

        # 화면에 표시
        cv2.imshow('Pixelated Webcam (Press q to quit, s to save)', pixelated_frame)

        # 키 입력 처리
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            screenshot_count += 1
            filename = f"webcam_screenshot_{screenshot_count}.jpg"
            cv2.imwrite(filename, pixelated_frame)
            print(f"📸 Screenshot saved: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Webcam closed")


def main():
    parser = argparse.ArgumentParser(description='2D Pixel Art Style Converter')
    parser.add_argument('mode', choices=['image', 'video', 'webcam', 'export-colormap'],
                        help='Processing mode: image, video, webcam, or export-colormap')
    parser.add_argument('-i', '--input', type=str, help='Input file path (for image/video mode)')
    parser.add_argument('-o', '--output', type=str, help='Output file path (for image/video mode)')
    parser.add_argument('-p', '--pixel-size', type=int, default=8,
                        help='Pixel size (default: 8)')
    parser.add_argument('-c', '--num-colors', type=int, default=12,
                        help='Number of colors (default: 12)')
    parser.add_argument('--colormap', type=str, help='Colormap file path (JSON format)')
    parser.add_argument('--sample-frames', type=int, default=10,
                        help='Number of frames to sample for colormap extraction from video (default: 10)')

    args = parser.parse_args()

    if args.mode == 'export-colormap':
        if not args.input or not args.colormap:
            print("❌ Error: --input and --colormap are required for export-colormap mode")
            return
        save_colormap(args.input, args.colormap, args.num_colors, args.sample_frames)

    elif args.mode == 'image':
        if not args.input or not args.output:
            print("❌ Error: --input and --output are required for image mode")
            return
        pixelate_2d_style(args.input, args.output, args.pixel_size, args.num_colors, args.colormap)

    elif args.mode == 'video':
        if not args.input or not args.output:
            print("❌ Error: --input and --output are required for video mode")
            return
        pixelate_video(args.input, args.output, args.pixel_size, args.num_colors, args.colormap)

    elif args.mode == 'webcam':
        pixelate_webcam(args.pixel_size, args.num_colors)


if __name__ == '__main__':
    main()
