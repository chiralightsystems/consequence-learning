"""The next-frame treatment uses the extended schedule and spatial targets."""

from .data import PushTData


class ImagePushTData(PushTData):
    image = True
