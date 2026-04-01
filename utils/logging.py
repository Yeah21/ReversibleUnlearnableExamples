import os
import sys
import time
import logging

def setup_logger(save_path, name=None):
    # models_root = '{}-time={}'.format(save_path, time.strftime("%a-%b-%d-%H:%M:%S-%Y", time.localtime()))
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    log_root = logging.getLogger(name)
    log_root.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s-%(message)s")
    handler_file = logging.FileHandler(os.path.join(save_path, "log.log"))
    handler_stream = logging.StreamHandler(sys.stdout)
    handler_file.setFormatter(formatter)
    handler_stream.setFormatter(formatter)
    log_root.addHandler(handler_file)
    log_root.addHandler(handler_stream)
    log_root.info('')
    return log_root