import multiprocessing
import queue
import time

import redis
import numpy as np
from collections import namedtuple

import config as cfg
from temperature.fuzzy_model import FuzzyModel
from utils import DeleteArchive, logger


class FuzzyDetector(multiprocessing.Process):
    def __init__(self, fuzzy_queue, face_queue):
        multiprocessing.Process.__init__(self)
        self.daemon = True
        self.active = True

        self.r = redis.Redis()

        self.fuzzy_queue = fuzzy_queue
        self.face_queue = face_queue

        self.refresh_time = None 
        self.refresh_last_time = 0

        ### app: Advanced ###
        self.model_samples = {0:25, 1:250, 2:750, 3:1200} 

        self.history = None # based on schedule
        
        ### ARCHIVE ###
        self.archive_last_time = 0

        self.Face = namedtuple("Face", "total_peak total_mean inner_peak inner_mean middle_peak middle_mean outer_peak outer_mean raw_frame time")

        self.model = FuzzyModel()

        self.update_settings()
        self.start()
    
    def addAndPredict(self, face, model_idx):
        
        # Before prediction specific hot-crops are added to fuzzy history.
        
        bucket = self.model.face_bucket[model_idx]

        bucket.append(face)
        if len(bucket) > self.history:
            bucket = bucket[-self.history:]
        self.model.set_statistics(model_idx)
        return 

    def process_face(self, frame):
        """
        Preprocess cropped face for fuzzy model.
        """
        size_y, size_x = frame.shape[0]/2, frame.shape[1]/2
        xx, yy = np.meshgrid(range(frame.shape[1]), range(frame.shape[0]), copy=False)
        dists = ((xx-size_x)**2 + (yy-size_y)**2)**0.5

        ratius = min(size_x, size_y)
        regions_peak, regions_mean = {}, {}
        prev_r = 0
        for r in cfg.REGIONS:
            regions_peak[r] = np.max(frame[np.logical_and(dists <= ratius*r , dists > ratius*prev_r)])
            regions_mean[r] = np.mean(frame[np.logical_and(dists <= ratius*r , dists > ratius*prev_r)])
            prev_r = r

        temp_peak = np.max(frame)
        temp_mean = np.mean(frame)
        
        peakCoordinates = np.where(frame == temp_peak)
        x = peakCoordinates[1][0]
        y = peakCoordinates[0][0]
        peakCoordinates = np.where(frame >= temp_peak-0.25)

        coordinates = []
        for i, peak_y in enumerate(peakCoordinates[0]):
            peak_x=  peakCoordinates[1][i]
            coordinates.append((peak_x, peak_y))

        return temp_peak, x, y, coordinates, regions_peak, regions_mean, temp_mean

    def detect(self, frame, model_idx, save: bool):
        temp_peak, peak_x, peak_y, coordinates, regions_peak, regions_mean, temp_mean = self.process_face(frame)
        face = self.Face(
            temp_peak, temp_mean, 
            regions_peak[cfg.REGIONS[0]], regions_mean[cfg.REGIONS[0]], 
            regions_peak[cfg.REGIONS[1]], regions_mean[cfg.REGIONS[1]], 
            regions_peak[cfg.REGIONS[2]], regions_mean[cfg.REGIONS[2]], 
            None,
            time.time()
        )
        if save:
            return self.addAndPredict(face, model_idx)
        else:
            return self.model.predict(face, model_idx)
        
    def update_settings(self):

        data = self.r.hmget("settings",
                            "scheduler",
                            "refresh")
        scheduler = int(data[0])
        refresh = int(data[1])

        self.history = self.model_samples[scheduler]
        self.refresh_time = refresh * 60 # min -> sec
        self.refresh_history(force=True)
        self.refresh_archive(force=True)


    def refresh_history(self, force=False):
        now = time.time()
        if now - self.refresh_last_time < self.refresh_time and force == False:
            return
        self.refresh_last_time = now

        # Iterate over each section of model container
        for model_index in range(cfg.MODEL_RESOLUTION):

            bucket = self.model.face_bucket[model_index]

            num_faces_in_bucket = len(bucket)

             # Too few faces to refresh
            if num_faces_in_bucket <= cfg.MIN_FACES_TO_KEEP:
                continue
            
            # Start deleting faces from oldest (index == 0)
            # Break if faces left in bucket == value in config
            faces_to_delete = [] # keeps indices
            i = 0
            while now-bucket[i].time > self.refresh_time:
                if num_faces_in_bucket - (i+1) < cfg.MIN_FACES_TO_KEEP:
                    break
                faces_to_delete.append(i)
                i += 1
                    
            if faces_to_delete:
                for i in reversed(faces_to_delete):
                    del bucket[i]
                self.model.set_statistics(model_index)
        
        logger.info("Fuzzy model refreshed")

    def refresh_archive(self, force=False):
        # Once a day runs DeleteArchive() thread and checks whether data is old enough to be deleted 
        now = time.time()
        if now - self.archive_last_time < 86400 and force == False: # once per 24h
            return
        self.archive_last_time = now
        DeleteArchive()

    def run(self):
        """
        This thread receives and sends fuzzy data depending on message type.
        """
        pubsub = self.r.pubsub(ignore_subscribe_messages=True)
        pubsub.subscribe("update_fever")

        while True:
            self.refresh_history() # daily update
            self.refresh_archive() # daily update

            if pubsub.get_message():
                self.update_settings()
                continue

            try:
                message = self.fuzzy_queue.get(block=False)

            except queue.Empty:
                time.sleep(0.01)
                pass
            else:

                if message["type"] == "predict":
                    pred = self.detect(message["data"], message["model"], False)
                    
                    output = {"type":"pred",
                              "id":message["id"],
                              "pred":pred}
                
                elif message["type"] == "add":
                    _ = self.detect(message["data"], message["model"], True)
                    
                    output = {"type":"mean",
                              "mean":self.model.mean_total_peak[message["model"]]}
                
                self.face_queue.put(output)


