import multiprocessing
import queue
import time
from math import sqrt
import numpy as np

from utils import get_health_class, get_model_ranges, SaveImage
import config as cfg


class Face:
    def __init__(self, id):
        self.age = 0
        self.id = id
        self.health = {"class":None, "value":None}
        self.health_state_per_zone = [0 for _ in range(cfg.MODEL_RESOLUTION)]
        self.temperature = None
        self.measured = False
        self.fever_detected = False
    
    def has_fever(self, index):
        if self.fever_detected:
            # To prevent from executing condition more than once (e.g. saving fever image to archive)
            return False
        else:
            self.health_state_per_zone[index] = 1 if self.health["class"] == "fever" else 0
            fever = sum(self.health_state_per_zone)/cfg.MODEL_RESOLUTION >= 0.2 # 6/10 zones were predicted as fever
            self.fever_detected = fever
            return fever


class FaceManager(multiprocessing.Process):
    def __init__(self, fuzzy_queue, face_queue):
        multiprocessing.Process.__init__(self)
        self.daemon = True
        self.active = True

        self.fuzzy_queue = fuzzy_queue
        self.face_queue = face_queue

        self.objects = {}
        self.crops = {}

        self.MAX_CROPS = 15
        self.model_ranges = get_model_ranges()

        # Common dictionaries dont't work with multiprocessing XD
        manager = multiprocessing.Manager()
        self.preds = manager.dict()
        self.ns = manager.Namespace()
        self.ns.true_diff = 0.0 # difference between avg temperature and 36.6

        self.start()

    def add_face(self, id) -> None:
        self.objects[id] = Face(id) # Add face to dictionary
        self.crops[id] = [[] for _ in range(cfg.MODEL_RESOLUTION)] # Create empty lists for holding face crops - check update_fuzzy_model()
    
    def age_all_objects(self):
        for id in list(self.objects.keys()):
            self.objects[id].age += 1

            if self.objects[id].age > 40:
                self.update_fuzzy_model(id)

                del self.crops[id]
                del self.objects[id]
                if id in self.preds:
                    del self.preds[id]
    
    def validate_crop(self, crop):
        # PITAGORAS
        h, w = crop.shape[:2]
        d =  sqrt(h**2 + w**2)

        if cfg.CV_VAL:
            if not cfg.CV_SIZE[0] < d < cfg.CV_SIZE[1]:
                # Face size not in range
                return False, None
            if not cfg.CV_TEMP[0] < np.max(crop) < cfg.CV_TEMP[1]:
                # Temperature value not in human range
                return False, None
            if h/w > 2.0 or w/h < 0.4:
                # width - height ratio not valid
                # Some faces, especially near image border, have more rectangular shape
                # This can lead to wrong prediction by temperature model
                return False, None

        fuzzy_index = 0
        # Check which model to choose
        for i, mr in enumerate(self.model_ranges):
            if mr[0] <= d < mr[1]:
                fuzzy_index = i
                break # size fits only one range
        
        return True, fuzzy_index
    
    def overwrite_bucket(self, bucket):
        # Case: a standing person/too large bucket may affect memory and computing time
        if len(bucket) > self.MAX_CROPS:
            bucket = bucket[1:]

    def measure_temperature(self, id, face, model):
        message = {"type":"predict",
                   "id":id,
                   "data":face,
                   "model":model}
        self.fuzzy_queue.put(message)
    
    def get_results(self, person):
        if person.id in self.preds:
            # Found data in fuzzy prediction dictionary

            fuzzy_pred = self.preds.pop(person.id)

            health = get_health_class(fuzzy_pred)

            person.health["value"] = fuzzy_pred
            person.health["class"] = health
            person.measured = False

    def update_state(self, id, crop):
        if not id in self.objects:
            self.add_face(id)

        ret, fuzzy_index = self.validate_crop(crop)
        person = self.objects[id] # Processed face

        if ret:
            person.age = 0
            person.temperature = np.max(crop) # Add current temperature to detected face

            crop_bucket = self.crops[id][fuzzy_index] # Bucket for face crops of computed range
            crop_bucket.append(crop) # Add crop to bucket
            self.overwrite_bucket(crop_bucket)            

            # person.measured flag controls flow of data in fuzzy queue                       
            if not person.measured:
                self.measure_temperature(id, crop, fuzzy_index)               
                person.measured = True
            else:
                self.get_results(person)
                if person.has_fever(fuzzy_index):
                    SaveImage(crop)

        return person

    def update_fuzzy_model(self, id):
        # Update model after deleting tracking object.
        # From gathered face crops pick best and send a message to fuzzy process.
        
        for i, bucket in enumerate(self.crops[id]):
            if bucket:
                # FIND BEST FACE IN CROPS
                required_bbox_len = (self.model_ranges[i][1] - self.model_ranges[i][0])/2 # mid value of each model index
                best_distance = None
                best_face = 0

                for j, face in enumerate(bucket):
                    # PITAGORAS
                    d =  sqrt(face.shape[0]**2 + face.shape[1]**2)
                    distance = abs(d-required_bbox_len)
                    if j == 0:
                        best_distance = distance
                    if distance < best_distance:
                        best_distance = distance
                        best_face = j
                
                message = {"type":"add",
                           "id":id,
                           "data":bucket[best_face],
                           "model":i}
                self.fuzzy_queue.put(message)

    def run(self):
        while self.active:
            try:
                message = self.face_queue.get(block=False)
            except queue.Empty:
                time.sleep(0.01)
                pass
            else:
                if message["type"] == "pred":
                    # Update prediction dictionary for received id
                    self.preds[message["id"]] = message["pred"]

                elif message["type"] == "mean":
                    # computed difference of real temperature
                    mean = message["mean"]
                    #self.ns.true_diff = 36.6 - mean if mean != None else self.ns.true_diff
        
