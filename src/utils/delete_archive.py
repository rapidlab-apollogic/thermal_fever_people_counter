import threading
from datetime import datetime
import os
import glob
import redis
from utils import logger
import config as cfg


class DeleteArchive(threading.Thread):
    def __init__(self):
        threading.Thread.__init__(self)
        self.daemon = True
        self.path = cfg.ARCHIVE_IMAGES_PATH
        self.r = redis.Redis()
        self.start()
    
    def delete_images(self):

        keep_days = int(self.r.hget("settings", "keepArchiveTime"))
        now = datetime.now()
        images = glob.glob(self.path+"*.png")
        removed = 0
        for img in images:
            image_timestamp = int(img.split("_")[-1].split(".")[0])
            image_dt = datetime.fromtimestamp(image_timestamp)

            if (now - image_dt).days > keep_days:
                os.remove(img)
                removed += 1
        
        logger.info(f"Archive cleared (from old images) - removed {removed} files")
    
    def run(self):
        self.delete_images()