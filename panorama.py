# -*- coding: utf-8 -*-
"""ДЗ 3. Панорама из перекрывающихся кадров и AR на плоскости."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать изображение: ' + str(path))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError('Ошибка кодирования: ' + str(path))
    encoded.tofile(path)


def _points_array(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError('Ожидается массив конечных точек размера N×2')
    return points


def normalize_points(points):
    """Нормализация Хартли: центроид 0, среднее расстояние sqrt(2)."""
    points = _points_array(points)
    if len(points) < 2:
        raise ValueError('Недостаточно точек для нормализации')
    center = points.mean(axis=0)
    centered = points - center
    mean_distance = np.linalg.norm(centered, axis=1).mean()
    if not np.isfinite(mean_distance) or mean_distance <= np.finfo(float).tiny:
        raise ValueError('Точки совпадают или масштаб не представим')
    scale = np.sqrt(2) / mean_distance
    transform = np.array([
        [scale, 0, -scale * center[0]],
        [0, scale, -scale * center[1]],
        [0, 0, 1],
    ])
    return centered * scale, transform


def dlt(src, dst):
    """Нормализованный DLT; H отображает src в dst, H[2,2]=1."""
    src, dst = _points_array(src), _points_array(dst)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError('Для DLT нужно не менее четырёх пар точек')

    src_normalized, src_transform = normalize_points(src)
    dst_normalized, dst_transform = normalize_points(dst)
    x = np.column_stack((src_normalized, np.ones(len(src))))
    u, v = dst_normalized.T
    equations = np.zeros((2 * len(src), 9))
    equations[::2, :3] = x
    equations[1::2, 3:6] = x
    equations[::2, 6:] = -u[:, None] * x
    equations[1::2, 6:] = -v[:, None] * x

    # Для 8×9 нужна полная Vᵀ, иначе SVD опустит вектор ядра.
    _, singular, vt = np.linalg.svd(equations, full_matrices=len(src) == 4)
    tolerance = singular[0] * max(equations.shape) * np.finfo(float).eps
    if singular[7] <= tolerance:
        raise ValueError('Вырожденная конфигурация точек')
    normalized = vt[-1].reshape(3, 3)
    if np.linalg.matrix_rank(normalized) < 3:
        raise ValueError('Гомография необратима')
    H = np.linalg.solve(dst_transform, normalized @ src_transform)
    if not np.isfinite(H).all() or abs(H[2, 2]) <= 1e-12 * np.linalg.norm(H[2]):
        raise ValueError('Гомографию нельзя привести к H[2,2]=1')
    return H / H[2, 2]


def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    """Свой цикл RANSAC, свой DLT, маска инлаеров в исходном порядке."""
    src, dst = _points_array(src), _points_array(dst)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError('Для RANSAC нужно не менее четырёх пар точек')
    if not np.isfinite(threshold) or threshold <= 0 or iterations < 1:
        raise ValueError('Порог и число итераций должны быть положительными')

    rng = np.random.default_rng(seed)
    best_model, best_mask = None, None
    best_score = (0, -np.inf)
    for _ in range(iterations):
        indices = rng.choice(len(src), 4, replace=False)
        try:
            H = dlt(src[indices], dst[indices])
        except (ValueError, np.linalg.LinAlgError):
            continue
        error = np.linalg.norm(project(src, H) - dst, axis=1)
        mask = error <= threshold
        count = int(mask.sum())
        if count >= 4:
            score = (count, -float(error[mask].mean()))
            if score > best_score:
                best_model, best_mask, best_score = H, mask, score

    if best_model is None:
        raise ValueError('RANSAC не нашёл согласованной гомографии')

    # Уточняем на полном консенсусе и возвращаем маску именно итоговой H.
    model, mask = best_model, best_mask
    for _ in range(3):
        try:
            refined = dlt(src[mask], dst[mask])
        except (ValueError, np.linalg.LinAlgError):
            break
        refined_mask = np.linalg.norm(project(src, refined) - dst, axis=1) <= threshold
        if refined_mask.sum() < 4:
            break
        stable = np.array_equal(mask, refined_mask)
        model, mask = refined, refined_mask
        if stable:
            break
    return model, mask


def _detect(image, extractor):
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = extractor.detectAndCompute(image, None)
    if descriptors is None:
        raise ValueError('На изображении нет признаков')
    return np.float64([point.pt for point in keypoints]), descriptors


def _feature_extractor(detector):
    if detector == 'sift':
        return cv2.SIFT_create(), cv2.NORM_L2
    if detector == 'orb':
        return cv2.ORB_create(nfeatures=2000), cv2.NORM_HAMMING
    raise ValueError('Неизвестный детектор: ' + str(detector))


def _match_features(first, second, norm, ratio):
    points1, descriptors1 = first
    points2, descriptors2 = second
    pairs = cv2.BFMatcher(norm).knnMatch(descriptors1, descriptors2, k=2)
    good = [m for neighbors in pairs if len(neighbors) == 2
            for m, n in [neighbors] if m.distance < ratio * n.distance]
    if len(good) < 4:
        raise ValueError('После ratio test осталось меньше четырёх пар')
    return (points1[[match.queryIdx for match in good]],
            points2[[match.trainIdx for match in good]])


def match_points(image1, image2, detector='sift', ratio=0.75):
    """SIFT/ORB и ratio test; вернуть две согласованные Nx2 матрицы."""
    if not 0 < ratio <= 1:
        raise ValueError('Ratio должен лежать в интервале (0, 1]')
    extractor, norm = _feature_extractor(detector)
    first = _detect(image1, extractor)
    second = _detect(image2, extractor)
    return _match_features(first, second, norm, ratio)


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def feather_blend(images, transforms):
    """H_i: кадр i → система первого кадра; чёрный цвет не означает пустоту."""
    if len(images) == 0 or len(images) != len(transforms):
        raise ValueError('Каждому изображению должна соответствовать гомография')
    bounds = []
    for image, H in zip(images, transforms):
        H = np.asarray(H, dtype=np.float64)
        corners = image_corners(image)
        denominators = corners @ H[2, :2] + H[2, 2]
        if denominators.min() <= 0 <= denominators.max():
            raise ValueError('Проективный горизонт пересекает кадр')
        bounds.append(project(corners, H))
    corners = np.concatenate(bounds)
    if not np.isfinite(corners).all():
        raise ValueError('Углы холста не конечны')
    low = np.floor(corners.min(axis=0))
    high = np.ceil(corners.max(axis=0))
    width, height = (int(length) for length in high - low + 1)
    if width * height > 60_000_000:
        raise ValueError('Слишком большой холст: проверьте матчи или уменьшите кадры')

    shift = np.array([[1, 0, -low[0]], [0, 1, -low[1]], [0, 0, 1]])
    color_sum = np.zeros((height, width, 3), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    for image, H, footprint in zip(images, transforms, bounds):
        x0, y0 = np.floor(footprint.min(axis=0) - low).astype(int)
        x1, y1 = np.ceil(footprint.max(axis=0) - low).astype(int) + 1
        size = (x1 - x0, y1 - y0)
        local = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ shift @ H
        color = cv2.warpPerspective(image.astype(np.float32), local, size)
        coverage = cv2.warpPerspective(np.ones(image.shape[:2], np.float32), local, size)
        inside = (coverage > 0).astype(np.uint8)
        # Нулевая рамка задаёт границу даже при полном покрытии области.
        padded = np.pad(inside, 1)
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        color_sum[y0:y1, x0:x1] += color * distance[..., None]
        weight_sum[y0:y1, x0:x1] += distance * coverage

    weights = weight_sum[..., None]
    np.divide(color_sum, weights, out=color_sum, where=weights > 0)
    np.clip(color_sum, 0, 255, out=color_sum)
    return np.rint(color_sum, out=color_sum).astype(np.uint8), shift


def smooth_homography(previous, current, corners, alpha=0.4):
    """EMA проекций углов: alpha=1 означает текущий кадр без сглаживания."""
    if not 0 < alpha <= 1:
        raise ValueError('Alpha должен лежать в интервале (0, 1]')
    if previous is None or alpha == 1:
        return np.asarray(current, dtype=np.float64).copy()
    old = project(corners, previous)
    new = project(corners, current)
    return dlt(corners, (1 - alpha) * old + alpha * new)


def overlay(frame, texture, H, opacity=0.8):
    """H переводит углы texture в координаты кадра."""
    if not 0 <= opacity <= 1:
        raise ValueError('Непрозрачность должна лежать в интервале [0, 1]')
    size = (frame.shape[1], frame.shape[0])
    warped = cv2.warpPerspective(texture.astype(np.float32), H, size)
    mask = cv2.warpPerspective(np.ones(texture.shape[:2], np.float32), H, size)
    # Warped уже умножен на маску на субпиксельной границе.
    result = frame * (1 - opacity * mask[..., None]) + opacity * warped
    return np.rint(result).clip(0, 255).astype(np.uint8)


def stitch(images, detector='sift', ratio=0.75, seed=0, *, anchor=0):
    if not 0 <= anchor < len(images):
        raise ValueError('Номер опорного кадра вне диапазона')
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(images)):
        a, b = match_points(images[i], images[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed)
        transforms.append(transforms[-1] @ H)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inlier_ratio=float(mask.mean()),
                            reprojection_px=float(error)))
    if anchor:
        into_anchor = np.linalg.inv(transforms[anchor])
        transforms = [into_anchor @ H for H in transforms]
    panorama, _ = feather_blend(images, transforms)
    return panorama, reports


def _visible_target(H, corners, frame):
    denominators = corners @ H[2, :2] + H[2, 2]
    if denominators.min() <= 0 <= denominators.max():
        return False
    projected = project(corners, H)
    if not np.isfinite(projected).all():
        return False
    quad = projected.astype(np.float32)
    height, width = frame.shape[:2]
    area = cv2.contourArea(quad, oriented=True)
    if not cv2.isContourConvex(quad) or not 16 <= area <= 4 * width * height:
        return False
    visible, _ = cv2.intersectConvexConvex(quad, image_corners(frame).astype(np.float32))
    return visible >= 0.1 * area


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4,
             display=False, corners_log=None):
    if not 0 < alpha <= 1:
        raise ValueError('Alpha должен лежать в интервале (0, 1]')
    extractor, norm = _feature_extractor(detector)
    ref_features = _detect(reference, extractor)
    corners = image_corners(reference)
    tex = cv2.resize(texture, (reference.shape[1], reference.shape[0]))
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise ValueError('Не удалось открыть видео/камеру')
    writer, previous, count, tracked = None, None, 0, 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            try:
                frame_features = _detect(frame, extractor)
                a, b = _match_features(ref_features, frame_features, norm, 0.75)
                H, mask = ransac_homography(a, b, iterations=150)
                if mask.sum() < 8 or mask.mean() < 0.20:
                    raise ValueError('Недостаточно подтверждённых совпадений')
                if not _visible_target(H, corners, frame):
                    raise ValueError('Некорректная проекция цели')
                smoothed = smooth_homography(previous, H, corners, alpha)
                frame = overlay(frame, tex, smoothed)
                previous = smoothed
                tracked += 1
            except (ValueError, np.linalg.LinAlgError):
                previous = None  # При потере цели старую H не рисуем.
            if corners_log is not None:
                projected = None if previous is None else project(corners, previous).tolist()
                corners_log.append(projected)
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 15
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError('Не удалось открыть выходное видео')
                writer.write(frame)
            if display:
                cv2.imshow('AR: Esc = выход', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    if not count:
        raise ValueError('Видео не содержит кадров')
    return dict(frames=count, tracked=tracked, fps=count / elapsed)


def main():
    parser = argparse.ArgumentParser(description='HW3: панорама и AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--anchor', type=int, default=1, help='Номер опорного кадра, начиная с 1')
    p.add_argument('--max-side', type=int, help='Максимальная длинная сторона входного кадра')
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON: src, dst (точные пары)')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--display', action='store_true')
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--corners-log', type=Path, help='JSON с углами цели по кадрам')
    args = parser.parse_args()
    if args.command == 'panorama':
        images = [read_image(p) for p in args.images]
        if args.max_side is not None:
            if args.max_side < 2:
                parser.error('--max-side должен быть не меньше 2')
            for i, frame in enumerate(images):
                scale = args.max_side / max(frame.shape[:2])
                if scale < 1:
                    width = max(1, round(frame.shape[1] * scale))
                    height = max(1, round(frame.shape[0] * scale))
                    images[i] = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        image, report = stitch(images, args.detector, seed=args.seed, anchor=args.anchor - 1)
        write_image(args.output, image)
        result = dict(shape=list(image.shape), pairs=report)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        corners_log = [] if args.corners_log else None
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, args.detector, alpha=args.alpha, display=args.display,
                          corners_log=corners_log)
        if args.corners_log:
            args.corners_log.parent.mkdir(parents=True, exist_ok=True)
            args.corners_log.write_text(json.dumps(corners_log, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
