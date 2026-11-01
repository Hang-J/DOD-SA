# Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import sys
import atexit

import paddle.distributed as dist

__all__ = ['setup_logger', 'setup_save_dir_logger']

logger_initialized = []
_terminal_log_file = None
_terminal_log_path = None
_origin_stdout = sys.stdout
_origin_stderr = sys.stderr


class _TeeStream(object):
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, data):
        self.stream.write(data)
        self.log_file.write(data)
        return len(data)

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return self.stream.isatty()

    def fileno(self):
        return self.stream.fileno()


def _refresh_stream_handlers():
    for logger_name in logger_initialized:
        logger = logging.getLogger(logger_name)
        for handler in logger.handlers:
            if isinstance(handler, logging.FileHandler):
                continue
            if isinstance(handler, logging.StreamHandler):
                if handler.stream is _origin_stderr:
                    handler.setStream(sys.stderr)
                else:
                    handler.setStream(sys.stdout)


def _close_terminal_log_file():
    global _terminal_log_file
    if _terminal_log_file is not None:
        try:
            if isinstance(sys.stdout, _TeeStream):
                sys.stdout = _origin_stdout
            if isinstance(sys.stderr, _TeeStream):
                sys.stderr = _origin_stderr
            _terminal_log_file.flush()
            _terminal_log_file.close()
        finally:
            _terminal_log_file = None


def setup_save_dir_logger(save_dir, filename='terminal.log'):
    global _terminal_log_file, _terminal_log_path

    if save_dir is None:
        return None

    log_path = filename if os.path.isabs(filename) else os.path.join(
        save_dir, filename)
    log_path = os.path.abspath(log_path)

    if _terminal_log_path == log_path:
        return log_path

    if _terminal_log_file is not None:
        _close_terminal_log_file()

    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    _terminal_log_file = open(log_path, mode='a', buffering=1, encoding='utf-8')
    _terminal_log_path = log_path
    sys.stdout = _TeeStream(_origin_stdout, _terminal_log_file)
    sys.stderr = _TeeStream(_origin_stderr, _terminal_log_file)
    _refresh_stream_handlers()
    atexit.register(_close_terminal_log_file)
    return log_path


def setup_logger(name="ppdet", output=None):
    """
    Initialize logger and set its verbosity level to INFO.
    Args:
        output (str): a file name or a directory to save log. If None, will not save log file.
            If ends with ".txt" or ".log", assumed to be a file name.
            Otherwise, logs will be saved to `output/log.txt`.
        name (str): the root module name of this logger

    Returns:
        logging.Logger: a logger
    """
    logger = logging.getLogger(name)
    if name in logger_initialized:
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(
        "[%(asctime)s] %(name)s %(levelname)s: %(message)s",
        datefmt="%m/%d %H:%M:%S")
    # stdout logging: master only
    local_rank = dist.get_rank()
    if local_rank == 0:
        ch = logging.StreamHandler(stream=sys.stdout)
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    # file logging: all workers
    if output is not None:
        if output.endswith(".txt") or output.endswith(".log"):
            filename = output
        else:
            filename = os.path.join(output, "log.txt")
        if local_rank > 0:
            filename = filename + ".rank{}".format(local_rank)
        dirname = os.path.dirname(filename)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        fh = logging.FileHandler(filename, mode='a')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter())
        logger.addHandler(fh)
    logger_initialized.append(name)
    return logger
