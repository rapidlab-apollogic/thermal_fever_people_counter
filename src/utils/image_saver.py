import threading
import time
import os
import glob
import json
import cv2
import redis
import config as cfg
from utils import alphanum_key, logger


class SaveImage(threading.Thread):
    def __init__(self, image):
        threading.Thread.__init__(self)
        self.daemon = True
        self.image = image
        self.path = cfg.ARCHIVE_IMAGES_PATH
        self.filename = None
        self.timestamp = int(time.time())
        self.r = redis.Redis()
        self.start()

    def save_image(self):
        image = cv2.normalize(self.image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        image = cv2.resize(image, (160, 200))
        
        image_color = cv2.applyColorMap(image, cv2.COLORMAP_INFERNO)
        self.filename = self.path + f"fever_{self.timestamp}.png"
        cv2.imwrite(self.filename, image_color)
    
    def push_notification(self):
        notification = {
            "type":"alert",
            "timestamp": self.timestamp,
            "message": "Fever detected",
            "srcPath":self.filename.split('frontend/')[1]
        }

        self.r.rpush("notification", json.dumps(notification))
        self.r.rpush("notification_aws", 1)
    
    def clean_archive(self):

        max_keep = int(self.r.hget("settings", "showLastImagesNumber"))
        images = glob.glob(self.path+"*.png")
        
        if len(images) > max_keep:
            images.sort(key=alphanum_key)
            images_to_delete = images[:-max_keep]

            for img in images_to_delete:
                os.remove(img)
            
            logger.info(f"Archive cleared (overloaded) - removed {len(images_to_delete)} files")

    def run(self):
        self.save_image()
        self.push_notification()
        self.clean_archive()
        self.r.hincrby("counter", "fever", 1)

        


