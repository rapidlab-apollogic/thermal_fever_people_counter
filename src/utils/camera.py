import numpy as np
import cv2
import redis

r = redis.Redis()

def get_temperature_celcius(temperature_kelvin):
    return temperature_kelvin / 100 - 273.15

def get_images(frame):
    image = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    image_gray = cv2.merge([image, image, image])
    image_color = cv2.applyColorMap(image, cv2.COLORMAP_INFERNO)
    return image_gray, image_color

def generator():
    #pubsub = r.pubsub(ignore_subscribe_messages=True)
    #pubsub.subscribe("frame_boson")
    while True:
        #message = pubsub.get_message(timeout=1)
        message = r.get("te_frame")
        if not message:
            continue
        #message = message.decode("utf-8")
        frame = np.frombuffer(message, dtype=np.uint16) # temperatures in Kelvin
        frame = cv2.imdecode(frame, cv2.IMREAD_UNCHANGED)
        frame = frame[1:,:] # w pierwszym rzedzie pikseli jakis syf sie robi i skacze 0/255
        frame = cv2.rotate(frame, cv2.ROTATE_180) # camera installed upside down

        temperature = get_temperature_celcius(frame)
        temperature -= 4.0 # -> 36.6
        image_gray, image_color = get_images(frame)

        yield image_gray, image_color, temperature

def stream_to_app(image):
    image = cv2.resize(image, (320,240)) # to fit app live view
    _, buf = cv2.imencode(".jpg", image)
    r.publish("stream_fever", buf.tobytes())
