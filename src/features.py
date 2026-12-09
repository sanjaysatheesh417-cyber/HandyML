def normalize_features(features):
    if len(features) != 63:
        raise ValueError(f"Expected 63 landmark value, got {len(features)}")

    points = [
        features[i: i + 3] for i in range(0, 63, 3)
    ]

    wrist_x, wrist_y, wrist_z = points[0]

    centered = [(x - wrist_x, y - wrist_y, z - wrist_z) for x,y,z in points]

    scale = max(max(abs(x), abs(y)) for x, y, z in centered)
    if scale == 0:
        scale = 1.0

    return [coordinate/scale for point in centered for coordinate in point]