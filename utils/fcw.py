import numpy as np

def estimate_distance(box_height, frame_height):
    # Simple approximation: bigger box height = closer
    if box_height <= 0:
        return 999

    ratio = box_height / frame_height
    distance = 1 / ratio   # closer => larger ratio => smaller distance
    return round(distance, 2)

def collision_warning(distance):
    if distance < 2:
        return "DANGER", (0, 0, 255)
    elif distance < 4:
        return "WARNING", (0, 255, 255)
    else:
        return "SAFE", (0, 255, 0)
