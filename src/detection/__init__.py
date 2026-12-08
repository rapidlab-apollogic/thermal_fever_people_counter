from .trt_wrapper import YoLov5TRT
import ctypes
import config as cfg

ctypes.CDLL(cfg.PLUGIN_LIBRARY)