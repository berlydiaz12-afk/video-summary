"""Estudio de un solo video: el resumen de ``preproc`` procedimiento por procedimiento, mostrando cuadros.

Uso (Jupyter/Colab)::

    from preproc import load_config
    from preproc_study import VideoStudy

    cfg = load_config("config.yaml")
    s = VideoStudy("video.mp4", cfg)
    s.run_decoding()
    s.run_frame_filtering()
    s.run_shot_detection()
    s.run_redundancy_removal()
    s.run_miniclips()
    s.run_swin_input()
    s.summary()
"""
from .frame_store import FrameStore
from .phash_view import hash_bits, phash_stages
from .study import PROCEDURES, VideoStudy

__version__ = "0.4.0"

__all__ = ["FrameStore", "PROCEDURES", "VideoStudy", "__version__", "hash_bits", "phash_stages"]
