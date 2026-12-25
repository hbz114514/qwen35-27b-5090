"""Diagnostic RGB overlay for weak spatial labels. No GUI required."""
import struct
import zlib
import numpy as np


def preview(path,rgb,reference,prediction):
    # Three frames. Circles are projected references, crosses are predictions.
    def chunk(kind,data):
        return (struct.pack(">I",len(data))+kind+data+
                struct.pack(">I",zlib.crc32(kind+data)))
    frames = []
    yy,xx = np.indices((256,256))
    for i in np.linspace(0,len(rgb)-1,3,dtype=int):
        frame = rgb[i].copy()
        for j,color in enumerate(((255,64,32),(0,240,255))):
            for ref,points in ((True,reference),(False,prediction)):
                if points is None:
                    continue
                u,v = points[i,j]
                if not (0<=u<1 and 0<=v<1):
                    continue
                dx,dy = abs(xx-int(256*u)),abs(yy-int(256*v))
                if ref:
                    mask = abs(np.hypot(dx,dy)-8)<1.2
                else:
                    mask = ((dx<=1)&(dy<=5))|((dx<=5)&(dy<=1))
                frame[mask] = color
        frames.append(frame)
    pixels = np.concatenate(frames,axis=1)
    raw = b"".join(b"\0"+line.tobytes() for line in pixels)
    header = struct.pack(">IIBBBBB",768,256,8,2,0,0,0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",header)+
                     chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b""))
