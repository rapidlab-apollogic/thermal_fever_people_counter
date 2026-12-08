import logging
import os
from logging.handlers import RotatingFileHandler

import config as cfg

os.makedirs(cfg.DEBUG_LOG_LOCATION, exist_ok=True)
os.makedirs(cfg.ERROR_LOG_LOCATION, exist_ok=True)

logger =  logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# persistent log for erros only
errors = RotatingFileHandler(cfg.ERROR_LOG_LOCATION+'errors.log', 
                                maxBytes=1024*1024*cfg.ERROR_LOG_MAX_BYTES, 
                                backupCount=cfg.ERROR_LOG_BACKUP_COUNT, 
                                encoding='utf8')
errors.setLevel(logging.ERROR)

# temporary log in tmp, removed on device reboot
debug = RotatingFileHandler(cfg.DEBUG_LOG_LOCATION+'debug.log', 
                                maxBytes=1024*1024*cfg.DEBUG_LOG_MAX_BYTES, 
                                backupCount=cfg.DEBUG_LOG_BACKUP_COUNT, 
                                encoding='utf8')
debug.setLevel(logging.DEBUG)

# console output
console = logging.StreamHandler()
console.setLevel(logging.INFO)

formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(module)s - %(message)s')
errors.setFormatter(formatter)
debug.setFormatter(formatter)
console.setFormatter(formatter)

logger.addHandler(errors)
logger.addHandler(debug)
logger.addHandler(console)
