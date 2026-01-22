def pothole_alert(pothole_count):
    if pothole_count > 0:
        return "POTHOLE AHEAD!", (0, 0, 255)
    return "ROAD OK", (0, 255, 0)
