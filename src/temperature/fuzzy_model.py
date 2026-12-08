import statistics
import simpful
import config as cfg

class FuzzyModel:
    def __init__(self):
        #-----STATISTICS BUCKETS-----#
        self.mean_total_peak = [[] for _ in range(cfg.MODEL_RESOLUTION)]
        self.sd_total_peak = [[] for _ in range(cfg.MODEL_RESOLUTION)]
        self.mean_outer_peak = [[] for _ in range(cfg.MODEL_RESOLUTION)]
        self.sd_outer_peak = [[] for _ in range(cfg.MODEL_RESOLUTION)]
        self.mean_middle_peak = [[] for _ in range(cfg.MODEL_RESOLUTION)]
        self.sd_middle_peak = [[] for _ in range(cfg.MODEL_RESOLUTION)]
        self.mean_inner_peak = [[] for _ in range(cfg.MODEL_RESOLUTION)]
        self.sd_inner_peak = [[] for _ in range(cfg.MODEL_RESOLUTION)]

        self.face_bucket=[[] for _ in range(cfg.MODEL_RESOLUTION)]

        # Create fuzzy model
        self.FS = simpful.FuzzySystem(show_banner=False)

        self.add_linguistic_variables()
        self.add_rules()

    def add_linguistic_variables(self):
        r_temp_1 = simpful.TriangleFuzzySet(-2.7, -2.7, 3.9, term="low")
        r_temp_2 = simpful.TriangleFuzzySet(1.2, 3.9, 3.9 , term="high")
        self.FS.add_linguistic_variable("REG_INNER_PEAK_STDEV", simpful.LinguisticVariable([r_temp_1, r_temp_2], universe_of_discourse=[-6, 6]))

        rm_temp_1 = simpful.TriangleFuzzySet(-2.7, -2.7, 3.9, term="low")
        rm_temp_2 = simpful.TriangleFuzzySet(1.2, 3.9, 3.9, term="high")
        self.FS.add_linguistic_variable("REG_MIDDLE_PEAK_STDEV", simpful.LinguisticVariable([rm_temp_1, rm_temp_2], universe_of_discourse=[-6, 6]))

        ro_temp_1 = simpful.TriangleFuzzySet(-2.7, -2.7, 3.9, term="low")
        ro_temp_2 = simpful.TriangleFuzzySet(1.2, 3.9, 3.9, term="high")
        self.FS.add_linguistic_variable("REG_OUTER_PEAK_STDEV", simpful.LinguisticVariable([ro_temp_1, ro_temp_2], universe_of_discourse=[-6, 6]))

        O_1 = simpful.TriangleFuzzySet(1, 1, 2, term="low")
        O_2 = simpful.TriangleFuzzySet(8, 9, 9, term="high")
        self.FS.add_linguistic_variable("DECISION", simpful.LinguisticVariable([O_1, O_2], universe_of_discourse=[1, 10]))

    def add_rules(self):
        R1 = "IF ((REG_INNER_PEAK_STDEV IS low) OR (REG_MIDDLE_PEAK_STDEV IS low)) THEN (DECISION IS low)"
        R2 = "IF ((REG_INNER_PEAK_STDEV IS high) OR (REG_MIDDLE_PEAK_STDEV IS high)) THEN (DECISION IS high)"
        R3 = "IF (REG_MIDDLE_PEAK_STDEV IS high) AND (REG_OUTER_PEAK_STDEV IS high) THEN (DECISION IS low)"
        R4 = "IF (REG_INNER_PEAK_STDEV IS high) AND (REG_OUTER_PEAK_STDEV IS high) THEN (DECISION IS low)"
        self.FS.add_rules([R1, R2, R3, R4])

    def set_statistics(self, model_index):

        bucket = self.face_bucket[model_index]

        num_faces_in_bucket = len(bucket)
        # Model needs data of at least n faces to start prediction
        if num_faces_in_bucket < 5: # At least 5 faces for model to work properly
            return

        vals = list(map(lambda f: f.total_peak, bucket))
        self.mean_total_peak[model_index] = sum(vals)/num_faces_in_bucket # mean peak temperature in whole image
        self.sd_total_peak[model_index] = statistics.stdev(vals) # standard deviation of all images in history

        vals = list(map(lambda f: f.outer_peak, bucket))
        self.mean_outer_peak[model_index] = sum(vals)/num_faces_in_bucket # mean peak temperature in outer image region
        self.sd_outer_peak[model_index] = statistics.stdev(vals) # standard deviation of all images in history

        vals = list(map(lambda f: f.middle_peak, bucket))
        self.mean_middle_peak[model_index] = sum(vals)/num_faces_in_bucket # mean peak temperature in middle image region
        self.sd_middle_peak[model_index] = statistics.stdev(vals) # standard deviation of all images in history

        vals = list(map(lambda f: f.inner_peak, bucket))
        self.mean_inner_peak[model_index] = sum(vals)/num_faces_in_bucket # mean peak temperature in inner image region
        self.sd_inner_peak[model_index] = statistics.stdev(vals) # standard deviation of all images in history

    def predict(self, face, model_index):
        # Model needs data of at least n (n == value in config) faces to start prediction
        if len(self.face_bucket[model_index]) < 5: # At least 5 faces for model to work properly
            return -1

        self.FS.set_variable("REG_TOTAL_PEAK_TEMP", face.total_peak) # total peak temperature of current face
        # how much current image differs from the those in history, measured relative to standard deviation, 
        # value of 3 means that current image differs from mean value of history by 3 standard deviations
        self.FS.set_variable("REG_TOTAL_PEAK_STDEV", (face.total_peak-self.mean_total_peak[model_index])/self.sd_total_peak[model_index]) 

        self.FS.set_variable("REG_INNER_PEAK_TEMP", face.inner_peak)
        self.FS.set_variable("REG_INNER_PEAK_STDEV", (face.inner_peak-self.mean_inner_peak[model_index])/self.sd_inner_peak[model_index]) 

        self.FS.set_variable("REG_MIDDLE_PEAK_TEMP", face.middle_peak)
        self.FS.set_variable("REG_MIDDLE_PEAK_STDEV", (face.middle_peak-self.mean_middle_peak[model_index])/self.sd_middle_peak[model_index]) 

        self.FS.set_variable("REG_OUTER_PEAK_TEMP", face.outer_peak)
        self.FS.set_variable("REG_OUTER_PEAK_STDEV", (face.outer_peak-self.mean_outer_peak[model_index])/self.sd_outer_peak[model_index]) 

        val = self.FS.inference()
        # value in range [0, 1], interpreted as:
        # [0; 3.333]:     normal temp
        # [3.333; 6.666]:   elevated
        # [6.666; 10]:     fever
        pred = val["DECISION"]/10.0

        pred = 0 if pred < 0 else pred
        pred = 1 if pred > 1 else pred

        return pred