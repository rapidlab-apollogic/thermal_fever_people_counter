import re
from random import randint
import cv2
import config as cfg


##### HUMAN SORTING #####

def tryint(s):
    """
    Return an int if possible, or `s` unchanged.
    """
    try:
        return int(s)
    except ValueError:
        return s

def alphanum_key(s):
    """
    Turn a string into a list of string and number chunks.

    >>> alphanum_key("z23a")
    ["z", 23, "a"]

    """
    return [ tryint(c) for c in re.split('([0-9]+)', s) ]

#########################


def scale_bbox(bbox, shape, padding=0):

    xmin, ymin, xmax, ymax = int(bbox[0])-padding, int(bbox[1])-padding, int(bbox[2])+padding, int(bbox[3])+padding

    xmin = 0 if xmin < 0 else xmin
    ymin = 0 if ymin < 0 else ymin
    xmax = shape[1] if xmax > shape[1] else xmax
    ymax = shape[0] if ymax > shape[0] else ymax

    return xmin, ymin, xmax, ymax

def draw_bbox(image, bbox, person):

    if person.health["class"] != None and person.temperature != None and person.age == 0:

        xmin, ymin, xmax, ymax = scale_bbox(bbox, image.shape)
        color = cfg.COLORS[person.health["class"]]
        text = f"T: {round(person.temperature, 1)}C" if not cfg.DEBUG else f"ID: {person.id} T:{round(person.temperature, 1)}C P:{person.health['value']}"

        cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color, 1)
        cv2.putText(image, text, (xmin, ymin-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 1)

def crop_face(temperature_array, bbox):
    xmin, ymin, xmax, ymax = scale_bbox(bbox, temperature_array.shape)
    return temperature_array[ymin:ymax, xmin:xmax]

def get_health_class(pred):
    if pred < 0:
        cls = "unknown"
    elif 0 <= pred <= cfg.REGIONS[0]:
        cls = "normal"
    elif cfg.REGIONS[0] < pred < cfg.REGIONS[1]:
        cls = "elevated"
    elif pred >= cfg.REGIONS[1]:
        cls = "fever"
    return cls

def get_model_ranges():
    model_ranges = []
    resolution = cfg.MODEL_RESOLUTION

    min_face_size = cfg.CV_SIZE[0]
    max_face_size = cfg.CV_SIZE[1]

    part = (max_face_size-min_face_size)//resolution
    for r in range(resolution):
        lower = min_face_size + (r * part)
        upper = lower + part if r+1 < resolution else max_face_size
        model_ranges.append((lower,upper))
    return model_ranges

