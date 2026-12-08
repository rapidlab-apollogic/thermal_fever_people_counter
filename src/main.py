from multiprocessing import Queue
from detection import YoLov5TRT
from tracking import Sort
from utils import generator, crop_face, draw_bbox, stream_to_app
import config as cfg
from face_manager import FaceManager
from temperature import FuzzyDetector

def main():
   
    model = YoLov5TRT()

    tracker = Sort(max_age=cfg.MAX_AGE, min_hits=cfg.MIN_HITS, iou_threshold=cfg.IOU_TH)

    fuzzy_queue = Queue()
    face_queue = Queue()

    face = FaceManager(fuzzy_queue, face_queue)
    FuzzyDetector(fuzzy_queue, face_queue)

    for image_gray, image_color, temperature in generator():

        predictions = model.infer(image_gray)
        predictions = tracker.update(predictions)

        for pred in predictions:
            if len(pred):
                bbox = pred[:4]
                id = int(pred[4])
        
                crop = crop_face(temperature, bbox)
            
                results = face.update_state(id, crop)

                draw_bbox(image_color, bbox, results)
                    
        face.age_all_objects()
        stream_to_app(image_color)

if __name__ == "__main__":  
    main()

    
    
