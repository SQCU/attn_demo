# an entry point. OUTSIDE the scope, so it may hold literals -- it is a script, not a model.
import logging

from models.encoder import Encoder

LEARNING_RATE = 3e-4
RUN_NAME = "clean-demo"
logging.getLogger(RUN_NAME).info("lr=%s", LEARNING_RATE)
