import logging
import os
import time


class RecordLog(object):
    """File + console logger. Unlike the original, it takes the config in
    (no module-level instantiation with import-time side effects) and uses a
    named logger instead of ``logging.basicConfig``."""

    def __init__(self, cfg, file_name="log.txt"):
        self.cfg = cfg
        build_time = "-".join(time.asctime(time.localtime(time.time())).strip().split(" ")[1:-1])
        build_time = "-".join(build_time.split(":"))
        log_file_name = cfg.log_name + "_" + build_time

        path = os.path.join(cfg.log_dir, log_file_name + "_" + file_name)
        date_format = "%m/%d/%Y %I:%M:%S %p"
        format_str = "%(asctime)s %(message)s"

        self.logger = logging.getLogger("bitenet" + log_file_name)
        self.logger.setLevel(logging.DEBUG)
        handler = logging.FileHandler(path)
        handler.setFormatter(logging.Formatter(format_str, datefmt=date_format))
        self.logger.addHandler(handler)
        self.logger.propagate = False

        self.add("model_utils parameters:--------------------", is_print=False)
        self.add(cfg.log_name, is_print=False)

    def add(self, content="-" * 30, is_print=True):
        if is_print:
            print(content)
        self.logger.info(content)

    def done(self):
        self.add("Done")
