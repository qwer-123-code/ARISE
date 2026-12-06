"""Public entry for the ARISE segmentor."""
from opencd.models.change_detectors.cellgate_encoder_decoder import (
    DIEncoderDecoder_MoE_CellGate as ARISE,
)

__all__ = ['ARISE']
