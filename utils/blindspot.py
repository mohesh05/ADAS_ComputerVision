def check_blindspot(cx, cy, frame_width, frame_height):
    # Define zones (left and right side)
    left_zone = (0, int(frame_height*0.4), int(frame_width*0.25), frame_height)
    right_zone = (int(frame_width*0.75), int(frame_height*0.4), frame_width, frame_height)

    x1, y1, x2, y2 = left_zone
    if x1 <= cx <= x2 and y1 <= cy <= y2:
        return "LEFT BLIND SPOT", (0, 0, 255)

    x1, y1, x2, y2 = right_zone
    if x1 <= cx <= x2 and y1 <= cy <= y2:
        return "RIGHT BLIND SPOT", (0, 0, 255)

    return "CLEAR", (0, 255, 0)
